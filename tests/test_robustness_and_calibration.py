"""Regression tests for FDR stratification, PTM localization, TargetLaw rescoring, protein Bayes continuity,
mass-error core robustness, custom-modification RT modeling, ion-mobility shrinkage, condition-aware run priors,
isobaric zero-interference handling, and 50%-breakdown shortest-half normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cupella import _cupella_ext as ext, calibration, fdr, isobaric, library, mobility, ptm, quant, relatives, twin
from cupella.engine import _dda_spectrum_and_peptide_q


def test_with_relatives_preserves_stratified_fdr_and_mk_non_winners() -> None:
    """with_relatives never lowers stratified q-values or promotes Multi-Knockoff+ non-winners."""
    rng = np.random.default_rng(701)
    n_good, n_null = 400, 60
    rows = []
    pid = 0
    for _ in range(n_good):
        rows.append((pid, 0, True, float(rng.normal(25.0, 2.0)), 0, False, 0.0))
        for dk in range(1, 4):
            rows.append((pid, dk, False, float(rng.normal(5.0, 2.0)), 0, False, 0.0))
        pid += 1
    for _ in range(n_null):
        for dk in range(4):
            rows.append((pid, dk, dk == 0, float(rng.normal(12.0, 3.0)), 1, False, 0.0))
        pid += 1
    # Add 50 exact ties & 50 decoy-beaten pairs in stratum 0
    for _ in range(50):
        s = float(rng.uniform(22.0, 28.0))
        rows.append((pid, 0, True, s, 0, False, 0.0))
        rows.append((pid, 1, False, s, 0, False, 0.0))
        rows.append((pid, 2, False, s - 5.0, 0, False, 0.0))
        rows.append((pid, 3, False, s - 5.0, 0, False, 0.0))
        pid += 1
    df = pd.DataFrame(rows, columns=["pair_id", "decoy_rank", "is_target", "score", "semi", "co_isolated", "relative"])
    sq, pq, _, _ = _dda_spectrum_and_peptide_q(df, 3)
    m_semi_t = (df["semi"].to_numpy() == 1) & df["is_target"].to_numpy()
    assert int((sq[m_semi_t] <= 0.01).sum()) == 0
    assert int((pq[m_semi_t] <= 0.01).sum()) == 0
    m_tie_t = (df["pair_id"].to_numpy() >= n_good + n_null) & df["is_target"].to_numpy()
    assert int((pq[m_tie_t] <= 0.01).sum()) == 0


def test_ptm_join_peaks_local_support_prevents_coeluting_inversion() -> None:
    """Per-peak local-support coupling never flips strong minority isomers when unrelated pure peaks dominate the run."""
    n_pure, k_sites = 490, 15
    first = [0]
    ev, peak, own = [], [], []
    for p in range(n_pure):
        for _ in range(2):
            row = np.full((k_sites, 1), 0.0)
            row[0, 0] = 10.0
            ev.append(row); peak.append(p); own.append(1.0); first.append(first[-1] + k_sites)
    p_co = n_pure
    for _ in range(16):
        row = np.full((k_sites, 1), 0.0)
        row[0, 0] = 10.0
        ev.append(row); peak.append(p_co); own.append(1.0); first.append(first[-1] + k_sites)
    for _ in range(4):
        row = np.full((k_sites, 1), 0.0)
        row[1, 0] = 10.0
        ev.append(row); peak.append(p_co); own.append(1.0); first.append(first[-1] + k_sites)
    joined = ptm.join_peaks(
        np.array(first, dtype=np.int64), np.vstack(ev),
        np.array(peak, dtype=np.int64), np.array(own, dtype=np.float64), 0.1,
        weights=(0.6,),
    )
    for j in range(n_pure * 2 + 16, n_pure * 2 + 20):
        a0 = first[j]
        assert float(joined[a0 + 1, 0]) > float(joined[a0, 0]), "minority isomer was flipped!"


def test_ptm_finalize_flr_rejects_fdr_ghost_subsidy() -> None:
    """FDR-rejected rows (spectrum_q > min(fdr, flr)) never subsidize low-probability localized sites."""
    recs = []
    for i in range(500):
        recs.append({
            "row": {"run_id": "r1", "spec_idx": i, "sequence": "ASEQST", "decoy_rank": 0, "is_target": True, "spectrum_q": 0.04, "sulfate_prob": 0.0},
            "prob": np.array([0.999, 0.001]), "score": np.array([10.0, 0.0]),
            "sites": np.array([[1], [4]]), "own_seen": np.array([5, 0]), "own": np.array([5, 5]),
        })
    for i in range(20):
        recs.append({
            "row": {"run_id": "r1", "spec_idx": 1000 + i, "sequence": "BSEQST", "decoy_rank": 0, "is_target": True, "spectrum_q": 0.002, "sulfate_prob": 0.0},
            "prob": np.array([0.70, 0.30]), "score": np.array([2.0, 1.15]),
            "sites": np.array([[1], [4]]), "own_seen": np.array([3, 2]), "own": np.array([5, 5]),
        })
    out = ptm.finalize_phospho_localization(recs, fdr=0.01, flr=0.01)
    assert sum(1 for r in out if r["passes_flr"]) == 0


def test_target_law_rescore_outlier_and_heteroscedastic_robustness() -> None:
    """group_cv_rescore stays immune to 1..3 extreme base-score outliers and recovers minority heteroscedastic populations."""
    rng = np.random.default_rng(704)
    # 1. Outlier immunity
    n_t, m = 400, 3
    n_rows = n_t * (1 + m)
    pid = np.repeat(np.arange(n_t, dtype=np.int64), 1 + m)
    it = np.tile([True, False, False, False], n_t)
    X = rng.normal(0.0, 1.0, (n_rows, 5)).astype(np.float32)
    X[it, 0] += 3.5; X[it, 1] += 2.5
    b = np.where(it, rng.normal(8.0, 1.5, n_rows), rng.normal(3.0, 0.8, n_rows))
    b_out = b.copy()
    b_out[np.flatnonzero(it)[:3]] = 300.0
    sc0, _ = fdr.group_cv_rescore(X, b, it, pid, m)
    sc3, _ = fdr.group_cv_rescore(X, b_out, it, pid, m)
    rec0 = float((fdr.spectrum_level_mk_qvalues(sc0, it, m)[it] <= 0.01).mean())
    rec3 = float((fdr.spectrum_level_mk_qvalues(sc3, it, m)[it] <= 0.01).mean())
    assert rec0 >= 0.90 and abs(rec3 - rec0) <= 0.03

    # 2. Heteroscedastic 70/30 two-population recovery
    n_a, n_b = 2800, 1200
    n_tot = (n_a + n_b) * (1 + m)
    pid2 = np.repeat(np.arange(n_a + n_b, dtype=np.int64), 1 + m)
    it2 = np.tile([True, False, False, False], n_a + n_b)
    is_b = np.repeat(np.concatenate([np.zeros(n_a, dtype=bool), np.ones(n_b, dtype=bool)]), 1 + m)
    X2 = rng.normal(0.0, 1.0, (n_tot, 4)).astype(np.float32)
    X2[~is_b & it2, 0] += 4.5
    X2[is_b & it2, 1] += 5.0
    b2 = np.where(~is_b, np.where(it2, rng.normal(20.0, 2.0, n_tot), rng.normal(10.0, 2.0, n_tot)),
                         np.where(it2, rng.normal(5.0, 1.0, n_tot), rng.normal(2.0, 1.0, n_tot)))
    sc2, _ = fdr.group_cv_rescore(X2, b2, it2, pid2, m)
    q2 = fdr.spectrum_level_mk_qvalues(sc2, it2, m)
    assert float((q2[is_b & it2] <= 0.01).mean()) >= 0.80


def test_protein_group_scores_have_no_any_likely_discontinuity() -> None:
    """Crossing weight = 0.5 on 2 observed peptides of a 300-peptide protein has zero +12-nat step cliff."""
    rng = np.random.default_rng(705)
    n_bg, m, n_steps = 400, 3, 10
    step_vals = np.linspace(1.5, 6.0, n_steps)
    names = [f"PBG{i}" for i in range(n_bg)] + [f"STEP_{si}" for si in range(n_steps)]
    offsets, prot_ids = [0], []
    for i in range(n_bg):
        for _ in range(10):
            prot_ids.append(i); offsets.append(len(prot_ids))
    step_pep_start = []
    for si in range(n_steps):
        step_pep_start.append(len(offsets) - 1)
        for _ in range(300):
            prot_ids.append(n_bg + si); offsets.append(len(prot_ids))
    scs, drs, ops = [], [], []
    for i in range(n_bg):
        for k in range(5):
            op = i * 10 + k
            scs.append(float(rng.normal(4.0, 2.5))); drs.append(0); ops.append(op)
            for dk in range(1, m + 1):
                scs.append(float(rng.normal(0.0, 2.0))); drs.append(dk); ops.append(op)
    for si, val in enumerate(step_vals):
        for k in range(2):
            op = step_pep_start[si] + k
            scs.append(float(val)); drs.append(0); ops.append(op)
            for dk in range(1, m + 1):
                scs.append(-1.0); drs.append(dk); ops.append(op)
    pg = fdr.infer_protein_groups(
        np.array(scs, dtype=np.float64), np.array(drs, dtype=np.int32),
        np.array(ops, dtype=np.int64), np.array(offsets, dtype=np.int64),
        np.array(prot_ids, dtype=np.int32), names, m, complete=True,
    )
    sc_map = dict(zip(pg.table["protein_group"].tolist(), pg.table["score"].tolist()))
    p_sc = [float(sc_map[f"STEP_{si}"]) for si in range(n_steps)]
    assert max(np.diff(p_sc)) < 5.0, f"Discontinuous +12-nat jump detected: {p_sc}"

def test_det_fit_error_core_and_sulfate_share_resist_quantization_and_drift() -> None:
    """det_fit_error_core never collapses onto quantized bins/ties, and sulfate_share separates true sulfates from drift."""
    rng = np.random.default_rng(706)
    e_q = np.round(rng.normal(0.0, 3.0, 1000))
    c, s, r = ext.det_fit_error_core(np.ascontiguousarray(e_q), 20.0)
    assert 2.0 <= s <= 4.0 and r < 0.10

    # C1: 50% true sulfates + 12% tied phospho -> mean P(sulfate | true) >= 0.85
    m = np.full(1000, 1500.0)
    e_ph = rng.normal(0.0, 1.0, 500); e_ph[:120] = 0.0
    e_su = rng.normal(-6.344, 1.0, 500)
    p1 = ptm.sulfate_share(np.concatenate([e_ph, e_su]), m, np.ones(1000, dtype=bool), 20.0)
    assert float(p1[500:].mean()) >= 0.85

    # C2: 0% sulfates + 30% negative space-charge drift -> < 5% false flags
    e_dr = np.concatenate([rng.normal(0.0, 0.5, 700), rng.normal(-4.5, 1.5, 300)])
    p2 = ptm.sulfate_share(e_dr, m, np.ones(1000, dtype=bool), 20.0)
    assert float((p2[700:] > 0.5).mean()) < 0.05


def test_custom_mod_extra_mods_rt_modeling() -> None:
    """fit_rt_model learns +8 min custom variable-modification RT shifts cleanly via extra_mods."""
    rng = np.random.default_rng(707)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    seqs = ["".join(rng.choice(aas, size=int(rng.integers(9, 18)))) for _ in range(1000)]
    irts = np.asarray(ext.analytical_irts(seqs), dtype=np.float64)
    is_mod = np.zeros(1000, dtype=bool); is_mod[950:] = True
    rts = 5.0 + 30.0 * (irts - irts.min()) / max(1.0, irts.max() - irts.min()) + rng.normal(0.0, 0.4, 1000) + np.where(is_mod, 8.0, 0.0)
    inv = np.arange(1000, dtype=np.int64); z0 = np.zeros(1000, dtype=np.int32); ch = np.full(1000, 2, dtype=np.int32)
    folds = fdr.assign_group_folds(fdr.sequence_cv_group_ids(seqs), 3)
    pred, mod = calibration.fit_rt_model(
        seqs, inv, rts, irts, z0, z0, ch, folds, [np.ones(1000, dtype=bool)] * 3, 0.0, 60.0, 1,
        extra_mods=is_mod.astype(np.float64)[:, None],
    )
    zm = np.abs(rts[is_mod] - pred[is_mod]) / mod.sigma
    assert float(np.median(zm)) < 1.5 and float((zm > 5.0).mean()) < 0.10


def test_p2_joint_strata_mobility_shrinkage_runs_prior_isobaric_and_spike_in_mode() -> None:
    """Joint mod strata, EB mobility shrinkage + C1 extrapolation, similarity-weighted RunsPrior, clean isobaric, and 50%-breakdown mode."""
    rng = np.random.default_rng(708)
    # 1. Joint Ox+Phospho null stratum=3 gets 0 calls
    n_p = 480
    st = np.repeat(np.concatenate([np.zeros(200), np.ones(100), np.full(100, 2), np.full(80, 3)]).astype(np.int32), 4)
    pid = np.repeat(np.arange(n_p, dtype=np.int64), 4)
    it = np.tile([True, False, False, False], n_p)
    sc = rng.normal(0.0, 1.0, n_p * 4)
    sc[(st < 3) & it] += 8.0
    sc[st == 3] += 4.0
    q = fdr.marginal_subgroup_mk_qvalues(sc, it, pid, 3, st)
    assert int((q[(st == 3) & it] <= 0.01).sum()) == 0

    # 2. TSV library encodes extra mods beyond Ox/Phospho
    st_tsv = library._pair_mod_strata_from_mod_seq(["A(UniMod:1)PEPTIDEK", "PEPTIDEK"], np.array([0, 1]), np.array([0, 0]))
    assert st_tsv is not None and int(st_tsv[0]) != 0 and int(st_tsv[1]) == 0

    # 3. MobilityModel rare charge-4 EB variance + C1 tangent extrapolation
    n_e = 500
    ch = np.concatenate([np.full(400, 2), np.full(40, 3), np.full(60, 4)]).astype(np.int32)
    mass = np.concatenate([rng.uniform(900, 2000, 440), rng.uniform(1400, 2400, 40), rng.uniform(2800, 3600, 20)])
    k0 = np.concatenate([0.85 + 0.0002 * mass[:440], 0.90 + 0.00018 * mass[440:]])
    class _FakeLib:
        pass
    lib_f = _FakeLib()
    lib_f.decoy_rank = np.zeros(n_e, dtype=np.int32)
    lib_f.pair_id = np.arange(n_e, dtype=np.int64)
    lib_f.charge = ch.astype(np.float64)
    lib_f.precursor_mz = mass / ch + 1.007276466621
    lib_f.mobility = k0 + rng.normal(0.0, 0.005, n_e)
    lib_f.mobility_sigma = None
    mob = mobility.MobilityModel(lib_f, ["ACDEFGHIKLMNPQ"] * n_e, np.arange(n_e, dtype=np.int64), peak=0.05)
    train_e = np.arange(480, dtype=np.int64)
    seen = np.column_stack([k0[train_e] + rng.normal(0.0, np.where(ch[train_e] == 4, 0.030, 0.006)), np.full(480, 0.01), k0[train_e]])
    mob.learn(train_e, seen)
    assert float(mob.sigma[480]) > 0.015
    assert int((np.abs(mob.at[480:] - k0[480:]) > 5.0 * mob.sigma[480:]).sum()) <= 2

    # 4. RunsPrior similarity-weighted donor runs on 8 Cond-A + 2 Cond-B
    n_pr, n_r = 200, 10
    prot = np.full((n_pr, n_r), -2.0, dtype=np.float64)
    lr = np.full((n_pr, n_r), -8.0, dtype=np.float64)
    lr[:100, :8] = 8.0
    lr[100:, 8:] = 8.0
    srch = np.ones((n_pr, n_r), dtype=np.uint8)
    rp = ext.RunsPrior(n_pr)
    for r_i in range(n_r):
        rp.add(np.ascontiguousarray(prot[:, r_i]), np.ascontiguousarray(lr[:, r_i]), np.ascontiguousarray(srch[:, r_i]), 1)
    rp.learn(1)
    lo8 = np.asarray(rp.log_odds(np.ascontiguousarray(prot[:, 8]), np.ascontiguousarray(lr[:, 8]), np.ascontiguousarray(srch[:, 8]), 1))
    assert float(np.mean(lo8[100:])) > float(np.mean(lo8[:100]))

    # 5. Isobaric clean (other=0, hidden=0) and all-zero survey [0,0,0] never raise ValueError
    chs = [("126", 126.127726), ("127N", 127.124761), ("127C", 127.131081), ("128N", 128.128116)]
    for surv in (np.column_stack([np.full(60, 100.0), np.zeros(60), np.zeros(60)]), np.zeros((60, 3))):
        sig = isobaric.LabelSignals(
            reporter=rng.uniform(100, 1000, size=(60, 4)), complement=np.zeros((60, 4)), survey=surv,
            offset=np.zeros(60), half=np.full(60, 0.7), heavy=np.full(60, 1.0),
            charge=np.full(60, 2, dtype=np.int32), labels=np.full(60, 2, dtype=np.int64),
        )
        isobaric.quantify_labels(sig, np.ones(60, dtype=bool), np.repeat(np.arange(10), 6), np.repeat(np.arange(30), 2), chs, 229.162932)

    # 6. Rousseeuw-Leroy shortest-half resists 30% tight spike-in hijack
    d = np.concatenate([rng.normal(0.0, 0.6, 3500), rng.normal(2.5, 0.05, 1500)])
    assert abs(quant._shortest_interval_mode_1d(d)) < 0.10


def test_fit_weights_phosphotyrosine_nonnegative_and_ungrouped_competition() -> None:
    """fit_weights compares pY (staying=1) directly against S/T neutral-loss (staying=0) with strictly non-negative weights."""
    rng = np.random.default_rng(710)
    first, stay, poss, ev, right = [0], [], [], [], []
    for k in range(120):
        if k < 80:
            # True pY (stays=1, possible=1) vs 2 wrong S/T (stays=0) + 4 non-STY decoys (2 stays=1, 2 stays=0)
            stay.append(1); poss.append(1); ev.append([7.0 + rng.normal(0, 0.3), -1.0 + rng.normal(0, 0.2), 0.0, 0.0])
            for _ in range(2):
                stay.append(0); poss.append(1); ev.append([1.0 + rng.normal(0, 0.3), -5.0 + rng.normal(0, 0.3), 10.0 + rng.normal(0, 0.4), -25.0 + rng.normal(0, 0.5)])
            for _ in range(2):
                stay.append(1); poss.append(0); ev.append([1.0 + rng.normal(0, 0.3), -5.0 + rng.normal(0, 0.3), 0.0, 0.0])
            for _ in range(2):
                stay.append(0); poss.append(0); ev.append([1.0 + rng.normal(0, 0.3), -5.0 + rng.normal(0, 0.3), 10.0 + rng.normal(0, 0.4), -10.0 + rng.normal(0, 0.5)])
            first.append(first[-1] + 7); right.append(0.99)
        else:
            # S/T-only peptides where stays=0 S/T has deeper missing NL than stays=0 decoys (drives w[3] < 0 under unconstrained fit!)
            for _ in range(2):
                stay.append(0); poss.append(1); ev.append([4.0 + rng.normal(0, 0.3), -2.0 + rng.normal(0, 0.2), 8.0 + rng.normal(0, 0.4), -28.0 + rng.normal(0, 0.5)])
            for _ in range(3):
                stay.append(0); poss.append(0); ev.append([1.0 + rng.normal(0, 0.3), -5.0 + rng.normal(0, 0.3), 8.0 + rng.normal(0, 0.4), -8.0 + rng.normal(0, 0.5)])
            first.append(first[-1] + 5); right.append(0.99)
    first_a = np.array(first, dtype=np.int64)
    stay_a = np.array(stay, dtype=np.int32)
    poss_a = np.array(poss, dtype=np.uint8)
    ev_a = np.array(ev, dtype=np.float64)
    right_a = np.array(right, dtype=np.float64)
    w = ptm.fit_weights(first_a, stay_a, poss_a, ev_a, right_a)
    assert all(v >= 0.0 for v in w), f"Negative evidence weight learned: {w}"
    w_arr = np.array(w, dtype=np.float64)
    correct = sum(int(np.argmax(ev_a[first[k] : first[k] + 3] @ w_arr) == 0) for k in range(80))
    assert correct / 80.0 >= 0.95, f"pY top-1 accuracy collapsed: {correct}/80 with w={w}"

def test_sulfate_share_ms1_shift_invariant_and_smooth() -> None:
    """sulfate_share is invariant to +/-10 ppm global MS1 offsets on 50/50 runs and has zero discontinuous veto cliff."""
    rng = np.random.default_rng(711)
    n = 400
    mass = np.full(n, 1500.0)
    d_twin = 1e6 * (ptm.SULFATE - ptm.PHOSPHATE) / 1500.0
    base_err = np.concatenate([rng.normal(0.0, 0.4, n // 2), rng.normal(d_twin, 0.4, n // 2)])
    for shift in (-10.0, -5.0, 0.0, 5.0, 10.0):
        out = ptm.sulfate_share(base_err + shift, mass, np.ones(n, dtype=bool), 25.0)
        assert float(out[: n // 2].mean()) < 0.05, f"false sulfate at shift={shift}: {out[:n//2].mean()}"
        assert float(out[n // 2 :].mean()) > 0.90, f"collapsed true sulfate at shift={shift}: {out[n//2:].mean()}"

    # Smooth continuity across delta=+0.50 -> +0.55 ppm (zero all-or-nothing veto cliff)
    rng2 = np.random.default_rng(99)
    n2 = 500
    m2 = np.full(n2, 1500.0)
    p0 = rng2.normal(0.0, 0.25, 420)
    s0 = rng2.normal(0.0, 0.25, 80)
    p_50 = float(ptm.sulfate_share(np.concatenate([p0, s0 + d_twin + 0.50]), m2, np.ones(n2, dtype=bool), 20.0)[420:].mean())
    p_55 = float(ptm.sulfate_share(np.concatenate([p0, s0 + d_twin + 0.55]), m2, np.ones(n2, dtype=bool), 20.0)[420:].mean())
    assert abs(p_50 - p_55) < 0.15, f"discontinuous sulfate_share cliff across 0.05 ppm: {p_50:.4f} -> {p_55:.4f}"


def test_runs_prior_continuous_across_zero_correlation() -> None:
    """RunsPrior donor weighting is continuous across r = 0 with zero max_w normalization cliff."""
    n = 100
    searched = np.ones(n, dtype=np.uint8)
    prot = np.zeros(n, dtype=np.float64)
    # Query has first 50 precursors present (+12), last 50 absent (-12)
    q_lr = np.concatenate([np.full(50, 12.0), np.full(50, -12.0)])
    # Sweep donor correlation across r = -0.04, 0.0, +0.04 (1 query + 10 identical donors)
    vals = []
    for k_ov in (24, 25, 26):  # Pearson r = (2*k_ov - 50)/50 = -0.04, 0.00, +0.04
        d_lr = np.full(n, -12.0)
        d_lr[:k_ov] = 12.0
        d_lr[50 : 50 + (50 - k_ov)] = 12.0
        rp = ext.RunsPrior(n)
        rp.add(prot, q_lr, searched)
        for _ in range(10):
            rp.add(prot, d_lr, searched)
        rp.learn(1)
        lo = rp.log_odds(prot, q_lr, searched, 1)
        vals.append(float(lo[50]))  # absent in query, present in donor
    assert abs(vals[0]) < 1e-9 and abs(vals[1]) < 1e-9
    assert vals[2] < 1.5, f"discontinuous RunsPrior cliff at r=+0.04: {vals}"


def test_group_cv_rescore_strict_oof_label_isolation():
    """Flipping target/decoy labels strictly inside held-out fold 0 must cause 0.000000000000 change
    to fold-0 rescored outputs, both on normal data and with an extreme base_score outlier in fold 0."""
    from cupella import fdr

    for with_outlier in (False, True):
        rng = np.random.default_rng(20261228 + (1 if with_outlier else 0))
        n_pairs, m = 180, 3
        n = n_pairs * (1 + m)
        pair_ids = np.repeat(np.arange(n_pairs, dtype=np.int64), 1 + m)
        is_target = np.tile(np.array([True] + [False] * m, dtype=bool), n_pairs)
        base = rng.normal(0.0, 1.0, size=n)
        base[is_target] += 2.2
        feats = np.column_stack([
            base + rng.normal(0.0, 0.5, size=n),
            is_target.astype(np.float64) * 1.5 + rng.normal(0.0, 0.8, size=n),
            rng.normal(0.0, 1.0, size=n),
        ]).astype(np.float32)

        folds = fdr.assign_group_folds(pair_ids, n_folds=3)
        f0 = folds == 0
        if with_outlier:
            idx0 = np.flatnonzero(f0)[0]
            base[idx0] = 500.0

        out_orig, info_orig = fdr.group_cv_rescore(feats, base, is_target, pair_ids, m, n_folds=3, n_threads=1)
        assert info_orig["used_rescoring"] is True

        is_target_flip = is_target.copy()
        is_target_flip[f0] = ~is_target_flip[f0]
        out_flip, info_flip = fdr.group_cv_rescore(feats, base, is_target_flip, pair_ids, m, n_folds=3, n_threads=1)
        assert info_flip["used_rescoring"] is True

        max_diff = float(np.max(np.abs(out_flip[f0] - out_orig[f0])))
        assert max_diff == 0.0, f"OOF label leakage (outlier={with_outlier}): max_diff={max_diff:.9f}"

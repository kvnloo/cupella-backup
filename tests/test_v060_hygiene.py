"""Tests for CUPELLA 0.6.0 hygiene: semi-tryptic/nonspecific decoy C-term symmetry & design dtype guards."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cupella import engine, _cupella_ext as ext


def test_semi_tryptic_and_nonspecific_decoy_kr_cterm_symmetry() -> None:
    prots = ["AAAVVVGGGKKKTTTQQQRRRSSSNNE", "MDDDVVVAAALLLKKKPPPEEEGGGGGGD", "ACDEFGHIKLMNPQRSTVWYAAAK"]
    for enz_code, lo, hi, mc in ((1, 7, 35, 2), (5, 8, 15, 0)):
        db = ext.build_digest_db(["P1", "P2", "P3"], prots, lo, hi, mc, 3, False, False, False, 0, True, False, 2, [], [], enz_code)
        sidx, _, dr, _, _, _ = db.peptidoform_summary()
        seqs = db.get_sequences(np.asarray(sidx, dtype=np.int32).tolist())
        dr_a = np.asarray(dr, dtype=np.int32)
        t_kr = float(np.mean([seqs[i][-1] in ("K", "R") for i in range(len(seqs)) if dr_a[i] == 0]))
        d_kr = float(np.mean([seqs[i][-1] in ("K", "R") for i in range(len(seqs)) if dr_a[i] > 0]))
        assert abs(t_kr - d_kr) < 1e-12, f"enzyme_code={enz_code}: T K/R={t_kr} vs D K/R={d_kr}"


def test_empty_pep_cols_and_design_complex_datetime_rejection() -> None:
    res = engine._empty_result("dia", [], {})
    assert "run_protein_q" in res.peptides.columns and "protein_q" in res.peptides.columns
    for bad in (
        pd.DataFrame({"run_id": np.array([1 + 2j, 3 + 4j])}),
        pd.DataFrame({"run_id": pd.to_datetime(["2026-01-01", "2026-01-02"])}),
        pd.DataFrame({"run_id": pd.to_timedelta(["1D", "2D"])}),
        pd.DataFrame({"run_id": pd.Series([1 + 0j, "r2"], dtype=object)}),
    ):
        with pytest.raises(ValueError, match="string or integer dtype"):
            engine._normalize_design(bad)


def test_a_run_too_small_to_learn_from_outranks_no_other_and_lib_m_guard(tmp_path) -> None:
    import cupella
    from cupella.library import SpectralLibrary
    sc = np.concatenate([np.linspace(100.0, 200.0, 20), np.linspace(-2.0, 5.0, 120)])
    ist = np.concatenate([np.arange(20) % 2 == 0, np.arange(120) % 2 == 0])
    pid = np.arange(140, dtype=np.int32)
    ridx = np.concatenate([np.zeros(20, dtype=np.int32), np.ones(120, dtype=np.int32)])
    al = np.concatenate([engine._odds_without_a_law(sc[ridx == r], ist[ridx == r], pid[ridx == r]) for r in range(2)])
    assert np.all(np.isfinite(al)) and float(np.max(al)) < 10.0

    mgf = tmp_path / "d.mzML"; mgf.write_text("<mzML/>")
    bad_lib = SpectralLibrary.__new__(SpectralLibrary)
    bad_lib.n_decoys_per_target = 1
    with pytest.raises(ValueError, match="n_decoys_per_target=3"):
        cupella.search(mgf, library=bad_lib)


def test_duplicate_tmt_kit_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate or conflicting TMT"):
        engine._parse_modifications_ext(["TMT10", "TMT10"])
    with pytest.raises(ValueError, match="Duplicate or conflicting TMT"):
        engine._parse_modifications_ext(["TMT16", "TMTpro"])


def test_many_runs_without_a_law_are_calibrated() -> None:
    """200 blank runs of a few peaks each: no pair is measured by its own decoys, so targets and decoys stay exchangeable and nothing is called."""
    rng = np.random.default_rng(123)
    n_runs = 200
    n_pairs_per_run = 4
    sc_l, tgt_l, pid_l, rid_l = [], [], [], []
    pid = 0
    for ri in range(n_runs):
        for _ in range(n_pairs_per_run):
            vals = rng.normal(size=4)
            for k in range(4):
                sc_l.append(vals[k]); tgt_l.append(k == 0); pid_l.append(pid); rid_l.append(ri)
            pid += 1
    sc = np.asarray(sc_l, dtype=np.float64)
    tgt = np.asarray(tgt_l, dtype=bool)
    pids = np.asarray(pid_l, dtype=np.int64)
    rids = np.asarray(rid_l, dtype=np.int32)
    pooled = np.concatenate([engine._odds_without_a_law(sc[rids == r], tgt[rids == r], pids[rids == r]) for r in range(n_runs)])
    assert np.all(np.isfinite(pooled))
    q_fast, _ = engine._fast_collapse_and_fdr(pooled, tgt, pids, np.arange(sc.size, dtype=np.int64), 3, sc.size, pid)
    assert int((tgt & (q_fast <= 0.01)).sum()) == 0
    assert int((tgt & (q_fast <= 0.05)).sum()) == 0


def test_duplicate_var_mod_and_uniform_subsample_no_phase_lock() -> None:
    with pytest.raises(ValueError, match="Duplicate variable modification"):
        engine._parse_modifications_ext(["Acetyl@K:42.010565", "DupAc@K:42.010565"])
    with pytest.raises(ValueError, match="Duplicate variable modification"):
        engine._parse_modifications_ext(["Acetyl@N-term", "Acetyl@N-term"])
    # Period-3 decoy array (3 * 80000 rows): integer stride // 80000 == 3 would hit ONLY rank 1!
    # _uniform_subsample must cover all 3 decoy ranks evenly (~1/3 each).
    ranks = np.tile(np.array([1, 2, 3], dtype=np.int32), 80000)
    sub = engine._uniform_subsample(ranks, 80000)
    assert sub.size == 80000
    counts = np.bincount(sub)[1:4]
    assert np.all(counts > 26000), f"Phase-locked decoy ranks: {counts}"
    for per in (2, 4, 32):
        arr_p = np.tile(np.arange(per, dtype=np.int32), 2000)
        sub_p = engine._uniform_subsample(arr_p, 2000)
        cp = np.bincount(sub_p, minlength=per)
        assert np.all(cp > (2000 // per) * 0.85), f"Phase-locked period {per}: {cp}"

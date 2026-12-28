"""Unit, differential-twin, invariance, and hostile-contract tests for CUPELLA."""

from __future__ import annotations

import inspect
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cupella
from protein_groups_reference import _splitmix64_str

from cupella import _cupella_ext as ext
from cupella import cli, fdr, library, ptm, quant, twin


def _write_synthetic_mgf(path: Path, n_spec: int, seed: int = 1, plant_seq: str | None = None) -> None:
    rng = np.random.default_rng(seed)
    with path.open("w", encoding="utf-8") as f:
        for i in range(n_spec):
            f.write("BEGIN IONS\n")
            f.write(f"TITLE=syn_{i}\nSCANS={i + 1}\nRTINSECONDS={60.0 + i * 0.5:.2f}\n")
            if plant_seq and i == 0:
                pm = twin.MASS_H2O + sum(twin.AA[c] for c in plant_seq)
                pmz = (pm + 2.0 * twin.MASS_PROTON) / 2.0
                f.write(f"PEPMASS={pmz:.6f} 100000\nCHARGE=2+\n")
                peaks = []
                pref = 0.0
                for j, c in enumerate(plant_seq):
                    pref += twin.AA[c]
                    if 1 <= j < len(plant_seq) - 1:
                        peaks.append((pref + twin.MASS_PROTON + 0.0002, 2000.0 * (j + 1)))
                        ym = (sum(twin.AA[x] for x in plant_seq) - pref) + twin.MASS_H2O
                        peaks.append((ym + twin.MASS_PROTON - 0.0002, 4000.0 * (len(plant_seq) - j)))
                peaks.sort()
                for m, v in peaks:
                    f.write(f"{m:.5f} {v:.1f}\n")
            else:
                pmz = float(rng.uniform(400.0, 950.0))
                z = int(rng.choice([2, 3]))
                f.write(f"PEPMASS={pmz:.5f} 10000\nCHARGE={z}+\n")
                mzs = np.sort(rng.uniform(150.0, 1400.0, size=35))
                ints = rng.exponential(500.0, size=35)
                for m, v in zip(mzs, ints):
                    f.write(f"{m:.4f} {v:.1f}\n")
            f.write("END IONS\n")


def test_version_and_api_contract() -> None:
    assert cupella.__version__ == "0.16.0"
    params = set(inspect.signature(cupella.search).parameters.keys())
    assert params == {"spectra", "fasta", "library", "modifications", "enzyme", "design", "label_impurities", "fdr", "flr", "threads", "decoy_seed"}


def test_twin_averagine_and_bennett_and_nnls() -> None:
    for m in (400.0, 1000.0, 2222.5, 4500.0):
        a = np.asarray(ext.averagine_envelope3(m), dtype=np.float64)
        b = np.asarray(twin.ref_averagine3(m), dtype=np.float64)
        assert np.max(np.abs(a - b)) < 1e-13
        assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-13

    assert twin.ref_bennett_chernoff(0.0, 1.0) == 0.0
    assert twin.ref_bennett_chernoff(2.0, 4.0, 1.0) == pytest.approx(4.0 * (1.5 * math.log(1.5) - 0.5), rel=1e-12)

    rng = np.random.default_rng(42)
    for _ in range(40):
        A = rng.exponential(1.0, size=(20, 6))
        b = rng.exponential(1.0, size=(20,))
        xf, conv, _ = ext.nnls(A, b)
        xr = twin.ref_nnls(A, b)
        assert conv
        assert np.max(np.abs(xf - xr)) < 1e-8


def test_twin_multi_knockoff_with_ties_and_global_null() -> None:
    rng = np.random.default_rng(7)
    for m in (1, 2, 3, 5):
        sc = rng.normal(0.0, 2.0, size=360)
        sc[:12] = sc[12:24]  # exact ties must be dropped symmetrically
        pid = np.repeat(np.arange(360 // (m + 1) + 1), m + 1)[:360]
        ist = np.zeros(360, dtype=bool)
        ist[:: (m + 1)] = True
        qf, _ = fdr.multi_knockoff_qvalues(sc, ist, pid, m)
        qr = np.asarray(twin.ref_multi_knockoff_q(sc, ist, pid, m), dtype=np.float64)
        assert np.max(np.abs(qf - qr)) < 1e-13
        assert np.all((qf >= 0.0) & (qf <= 1.0))

    # Global null sanity: pure noise with m=3 across 2000 pairs should not flood q<=0.01
    n_pairs = 2000
    sc0 = rng.normal(0.0, 1.0, size=n_pairs * 4)
    pid0 = np.repeat(np.arange(n_pairs), 4)
    ist0 = np.zeros(n_pairs * 4, dtype=bool)
    ist0[::4] = True
    q0, _ = fdr.multi_knockoff_qvalues(sc0, ist0, pid0, 3)
    assert int((ist0 & (q0 <= 0.01)).sum()) == 0


def test_twin_laplace_bayes_pg() -> None:
    bfs = [1.0, 15.0, 0.2, 200.0]
    lb = twin.ref_laplace_bayes_pg(bfs, k_razor=6)
    assert math.isfinite(lb) and lb > 0.0
    assert twin.ref_laplace_bayes_pg([0.1, 0.1], k_razor=2) < 0.0


def test_maxlfq_exact_fold_change_and_missingness() -> None:
    # 5 peptides x 4 runs with known shifts [0, +1, -2, +3] and missing entries
    shifts = np.array([0.0, 1.0, -2.0, 3.0])
    base = np.array([20.0, 18.5, 22.0, 19.0, 21.0])[:, None]
    M = base + shifts[None, :]
    M[0, 1] = np.nan
    M[2, 3] = np.nan
    M[4, 0] = np.nan
    prof = quant.maxlfq_rollup(M)
    est = prof - prof[0]
    assert np.allclose(est, shifts, atol=1e-10)

    # Disconnected components stay finite and isolated all-NaN run stays NaN
    M2 = np.full((3, 3), np.nan)
    M2[0, 0] = 20.0
    M2[0, 1] = 22.0
    p2 = quant.maxlfq_rollup(M2)
    assert abs((p2[1] - p2[0]) - 2.0) < 1e-10
    assert np.isnan(p2[2])


def test_hostile_contracts_and_oncourse_exits(tmp_path: Path) -> None:
    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nALGYVDSQGK\n>P2\nVLSPADKTNVK\n", encoding="utf-8")
    mgf = tmp_path / "tiny.mgf"
    _write_synthetic_mgf(mgf, 15, seed=3, plant_seq="ALGYVDSQGK")

    assert cli.main(["search", str(tmp_path / "missing.mzML"), "--fasta", str(fa), "--out", str(tmp_path / "o1")]) == 2
    assert cli.main(["search", str(mgf), "--out", str(tmp_path / "o2")]) == 2

    trunc = tmp_path / "trunc.mzML"
    trunc.write_text('<mzML><run><spectrumList><spectrum id="scan=1">', encoding="utf-8")
    assert cli.main(["search", str(trunc), "--fasta", str(fa), "--out", str(tmp_path / "o3")]) == 2

    # Symlink clobber refusal (OnCourse)
    o4 = tmp_path / "o4"
    o4.mkdir()
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("KEEP", encoding="utf-8")
    os.symlink(sentinel, o4 / "psms.tsv")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(o4)]) == 2
    assert sentinel.read_text(encoding="utf-8") == "KEEP"

    # Valid run writes atomic JSON with allow_nan=False and clean exit 0
    o5 = tmp_path / "o5"
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--threads", "2", "--out", str(o5), "--h5ad"]) == 0
    diag = json.loads((o5 / "diagnostics.json").read_text(encoding="utf-8"))
    assert diag["nan_count"] == 0 and diag["inf_count"] == 0
    assert (o5 / "psms.tsv").is_file() and (o5 / "protein_matrix.h5ad").is_file()


def test_synthetic_null_zero_discoveries_and_determinism(tmp_path: Path) -> None:
    fa = tmp_path / "prots.fasta"
    rng = np.random.default_rng(11)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    with fa.open("w", encoding="utf-8") as f:
        for i in range(40):
            seq = "".join(rng.choice(aa, size=120))
            f.write(f">P{i:03d}\n{seq}\n")
    mgf = tmp_path / "null.mgf"
    _write_synthetic_mgf(mgf, 200, seed=99)
    r1 = cupella.search(mgf, fa, threads=1)
    r4 = cupella.search(mgf, fa, threads=4)
    n_fp = int((r1.psms["is_target"] & (r1.psms["spectrum_q"] <= 0.01)).sum()) if not r1.psms.empty else 0
    assert n_fp == 0
    if not r1.psms.empty:
        s1 = r1.psms.sort_values(["scan_num", "sequence", "charge", "decoy_rank"]).reset_index(drop=True)
        s4 = r4.psms.sort_values(["scan_num", "sequence", "charge", "decoy_rank"]).reset_index(drop=True)
        assert np.array_equal(s1["score"].to_numpy(), s4["score"].to_numpy())
        assert np.array_equal(s1["spectrum_q"].to_numpy(), s4["spectrum_q"].to_numpy())


def test_digest_db_and_library_determinism_and_il_no_collision() -> None:
    names = ["P1", "P2"]
    seqs = ["MPEPTIDEKALGYVDSQGKRILVVTTAAK", "MGLSPADKTNVKAAWGKVGAHAGEYGAEALER"]
    d1 = ext.build_digest_db(names, seqs, 7, 30, 1, 3, False, False, False, 0, True, True, 1)
    d4 = ext.build_digest_db(names, seqs, 7, 30, 1, 3, False, False, False, 0, True, True, 4)
    assert d1.n_pairs == d4.n_pairs
    s1 = d1.peptidoform_summary()
    s4 = d4.peptidoform_summary()
    for a, b in zip(s1, s4):
        assert np.array_equal(a, b)


def test_h5ad_symlink_and_empty_zero_hit(tmp_path: Path) -> None:
    import anndata as ad

    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nALGYVDSQGK\n", encoding="utf-8")
    mgf = tmp_path / "tiny.mgf"
    _write_synthetic_mgf(mgf, 5, seed=3, plant_seq="ALGYVDSQGK")

    # Symlink at final protein_matrix.h5ad must raise ValueError / CLI exit 2 without touching target
    o_sym = tmp_path / "o_sym"
    o_sym.mkdir()
    sent1 = tmp_path / "sent1.txt"
    sent1.write_text("KEEP1", encoding="utf-8")
    os.symlink(sent1, o_sym / "protein_matrix.h5ad")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(o_sym), "--h5ad"]) == 2
    assert (o_sym / "protein_matrix.h5ad").is_symlink()
    assert sent1.read_text(encoding="utf-8") == "KEEP1"

    # Symlink at legacy fixed temp path .protein_matrix.h5ad.tmp must not be followed
    o_tmp = tmp_path / "o_tmp"
    o_tmp.mkdir()
    sent2 = tmp_path / "sent2.txt"
    sent2.write_text("KEEP2", encoding="utf-8")
    os.symlink(sent2, o_tmp / ".protein_matrix.h5ad.tmp")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(o_tmp), "--h5ad"]) == 0
    assert sent2.read_text(encoding="utf-8") == "KEEP2"
    assert (o_tmp / "protein_matrix.h5ad").is_file()

    # Zero-hit search with --h5ad must exit 0 and produce an empty (1 x 0) AnnData
    mgf_miss = tmp_path / "miss.mgf"
    mgf_miss.write_text("BEGIN IONS\nTITLE=m\nSCANS=1\nRTINSECONDS=60\nPEPMASS=999.12345 1000\nCHARGE=2+\n200.1 100\nEND IONS\n", encoding="utf-8")
    o_zero = tmp_path / "o_zero"
    assert cli.main(["search", str(mgf_miss), "--fasta", str(fa), "--out", str(o_zero), "--h5ad"]) == 0
    a0 = ad.read_h5ad(o_zero / "protein_matrix.h5ad")
    assert a0.shape == (1, 0)


def test_empty_and_garbage_mgf_exit2(tmp_path: Path) -> None:
    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nALGYVDSQGK\n", encoding="utf-8")
    empty = tmp_path / "empty.mgf"
    empty.write_text("", encoding="utf-8")
    garbage = tmp_path / "garbage.mgf"
    garbage.write_text("not a valid mgf file at all\n123 456\n", encoding="utf-8")
    assert cli.main(["search", str(empty), "--fasta", str(fa), "--out", str(tmp_path / "oe")]) == 2
    assert cli.main(["search", str(garbage), "--fasta", str(fa), "--out", str(tmp_path / "og")]) == 2


def test_insilico_library_exact_precursor_mz_parity(tmp_path: Path) -> None:
    fa = tmp_path / "p.fasta"
    fa.write_text(">P1\nALGYVDSQGKVLSPADKTNVKAAWGKVGAHAGEYGAEALER\n", encoding="utf-8")
    lib = library.build_insilico_library(ext, fa, mz_min=300.0, mz_max=1500.0, n_decoys_per_target=3, max_missed=0)
    assert lib.n_prec > 0
    for pid in np.unique(lib.pair_id):
        m = lib.pair_id == pid
        pmzs = lib.precursor_mz[m]
        assert np.allclose(pmzs, pmzs[0], atol=1e-12, rtol=0.0)


def test_fasta_permutation_invariance(tmp_path: Path) -> None:
    recs = [(f"P{i}", s) for i, s in enumerate([
        "ALGYVDSQGK", "VLSPADKTNVK", "AAWGKVGAHAGEYGAEALER", "LHVDPENFR", "LLGNVLVCVLAHHFGK",
    ])]
    fa1 = tmp_path / "f1.fasta"
    fa2 = tmp_path / "f2.fasta"
    fa1.write_text("".join(f">{n}\n{s}\n" for n, s in recs), encoding="utf-8")
    fa2.write_text("".join(f">{n}\n{s}\n" for n, s in reversed(recs)), encoding="utf-8")
    mgf = tmp_path / "m.mgf"
    _write_synthetic_mgf(mgf, 30, seed=5, plant_seq="ALGYVDSQGK")
    r1 = cupella.search(mgf, fa1, threads=2)
    r2 = cupella.search(mgf, fa2, threads=2)
    s1 = r1.psms.sort_values(["scan_num", "sequence", "charge", "decoy_rank"]).reset_index(drop=True)
    s2 = r2.psms.sort_values(["scan_num", "sequence", "charge", "decoy_rank"]).reset_index(drop=True)
    assert np.array_equal(s1["sequence"].to_numpy(), s2["sequence"].to_numpy())
    assert np.allclose(s1["score"].to_numpy(), s2["score"].to_numpy(), atol=1e-10, rtol=0.0)


def test_picked_protein_group_matches_laplace_bayes_twin() -> None:
    # Verify fdr.picked_protein_group_fdr uses the exact same Gauss-Legendre Beta(1,1) marginal LLR
    # via monotonic ordering against twin.ref_laplace_bayes_pg on 60 paired proteins (enough to activate PAVA).
    rng = np.random.default_rng(19)
    n_prot = 60
    m = 3
    scores, ist, drs, ops = [], [], [], []
    off = [0]
    pids = []
    op_id = 0
    for p in range(n_prot):
        k = 2 if p < 20 else 1
        for _ in range(k):
            pids.append(p)
            off.append(len(pids))
            for dr in range(m + 1):
                sc = float(rng.normal(6.0, 0.8)) if (dr == 0 and p < 20) else float(rng.normal(0.0, 1.0))
                scores.append(sc); ist.append(dr == 0); drs.append(dr); ops.append(op_id)
            op_id += 1
    pnames = [f"P{i:03d}" for i in range(n_prot)]
    rows, _ = fdr.picked_protein_group_fdr(
        np.array(scores), np.array(ist), np.array(drs), np.array(ops),
        np.array(off, dtype=np.int64), np.array(pids, dtype=np.int32), pnames, m,
    )
    assert len(rows) > 0
    # True 2-peptide proteins must outscore null single-peptide decoys and stay finite
    t_true = [r["score"] for r in rows if r["is_target"] and r["group_id"] < 20]
    d_null = [r["score"] for r in rows if not r["is_target"]]
    assert all(math.isfinite(x) for x in t_true + d_null)
    assert min(t_true) > np.median(d_null)
    # Cross-check exact quadrature against scipy.integrate.quad on a nontrivial Bayes-factor vector
    from scipy.integrate import quad
    bfs = [0.25, 3.5, 18.0]
    k_razor = 5
    gl_val = twin.ref_laplace_bayes_pg(bfs, k_razor)
    quad_val, _ = quad(lambda th: ((1.0 - th) ** (k_razor - len(bfs))) * np.prod([(1.0 - th) + th * b for b in bfs]), 0.0, 1.0)
    assert gl_val == pytest.approx(math.log(quad_val), abs=1e-12)

    # Direct fast-kernel-vs-twin numeric parity across every returned protein group (incl. n_obs < k_razor),
    # matching the 5-fold protein-group-disjoint cross-fitted isotonic (PAVA) Bayes factors.
    from scipy.optimize import isotonic_regression

    rng2 = np.random.default_rng(101)
    n_p2 = 50
    sc2, ist2, dr2, op2, off2, pid2 = [], [], [], [], [0], []
    prot_ops: dict[int, list[int]] = {}
    cur_op = 0
    for p in range(n_p2):
        k = 3 if p < 10 else (2 if p < 25 else 1)
        prot_ops[p] = []
        for _ in range(k):
            prot_ops[p].append(cur_op)
            pid2.append(p)
            off2.append(len(pid2))
            for dr in range(m + 1):
                if k >= 2 and dr > 0 and rng2.random() < 0.25:
                    continue
                val = float(rng2.normal(5.5, 1.0)) if (dr == 0 and p < 20) else float(rng2.normal(0.0, 1.0))
                sc2.append(val); ist2.append(dr == 0); dr2.append(dr); op2.append(cur_op)
            cur_op += 1
    pnames2 = [f"Q{i:03d}" for i in range(n_p2)]
    rows2, _ = fdr.picked_protein_group_fdr(
        np.array(sc2, dtype=np.float64), np.array(ist2, dtype=bool),
        np.array(dr2, dtype=np.int32), np.array(op2, dtype=np.int32),
        np.array(off2, dtype=np.int64), np.array(pid2, dtype=np.int32), pnames2, m,
    )
    assert len(rows2) > 0
    best_pep = {(int(o), int(d)): float(s) for s, o, d in zip(sc2, op2, dr2)}
    op_to_p = {o: p for p, ops_l in prot_ops.items() for o in ops_l}
    p_fold = {p: int(_splitmix64_str(pnames2[p]) % 5) for p in range(n_p2)}
    keys = sorted(best_pep.keys())
    k_sc = np.array([best_pep[k] for k in keys], dtype=np.float64)
    k_ist = np.array([k[1] == 0 for k in keys], dtype=bool)
    k_fold = np.array([p_fold[op_to_p[k[0]]] for k in keys], dtype=np.int32)
    m_f = float(m)
    pd_cap = m_f / (m_f + 1.0)
    k_bf = np.ones(len(keys), dtype=np.float64)
    for fld in range(5):
        vm = k_fold == fld
        if not vm.any():
            continue
        tm = ~vm
        n_dec_tr = int((tm & ~k_ist).sum())
        n_tgt_tr = int((tm & k_ist).sum())
        tr_sc = k_sc[tm]
        ux, inv = np.unique(tr_sc, return_inverse=True)
        cnt = np.bincount(inv).astype(np.float64)
        dsum = np.bincount(inv, weights=(~k_ist[tm]).astype(np.float64))
        iso = isotonic_regression(dsum / cnt, weights=cnt, increasing=False)
        py_hat = np.clip(iso.x, 0.0, pd_cap)
        pd_floor = 0.5 / float(n_dec_tr)
        pd_tr_t = np.maximum(np.interp(tr_sc[k_ist[tm]], ux, py_hat), pd_floor)
        pep_tr_t = np.clip((pd_tr_t / (1.0 - pd_tr_t)) / m_f, 1e-6, 1.0)
        pi1 = float(np.clip(float(np.sum(1.0 - pep_tr_t)) / float(n_tgt_tr), 1e-4, 0.99))
        pd_val = np.maximum(np.interp(k_sc[vm], ux, py_hat), pd_floor)
        pep_val = np.clip((pd_val / (1.0 - pd_val)) / m_f, 1e-6, 1.0)
        k_bf[vm] = ((1.0 - pep_val) / pep_val) * ((1.0 - pi1) / pi1)
    bf_map = dict(zip(keys, k_bf.tolist()))
    # Compute rank-symmetric continuous peptide weights (identical to protein_core.hpp!)
    k_pt = np.zeros(len(keys), dtype=np.float64)
    for fld in range(5):
        vm = k_fold == fld
        if not vm.any():
            continue
        tm = ~vm
        tr_sc = k_sc[tm]
        ux, inv = np.unique(tr_sc, return_inverse=True)
        cnt = np.bincount(inv).astype(np.float64)
        dsum = np.bincount(inv, weights=(~k_ist[tm]).astype(np.float64))
        iso = isotonic_regression(dsum / cnt, weights=cnt, increasing=False)
        py_hat = np.clip(iso.x, 0.0, pd_cap)
        pd_val = np.interp(k_sc[vm], ux, py_hat)
        k_pt[vm] = 1.0 - np.clip((pd_val / np.maximum(1e-12, 1.0 - pd_val)) / m_f, 0.0, 1.0)
    op_w_map: dict[int, float] = {}
    for (o_k, _), pt_v in zip(keys, k_pt.tolist()):
        op_w_map[o_k] = max(op_w_map.get(o_k, 0.0), pt_v)
    name_to_idx = {nm: idx for idx, nm in enumerate(pnames2)}
    checked_partial = False
    for row in rows2:
        p_idx = name_to_idx[row["leading_protein"]]
        razor_ops = [o for o in prot_ops[p_idx] if any((o, d) in best_pep for d in range(m + 1))]
        dr = int(row["decoy_rank"])
        obs_ops = [o for o in razor_ops if (o, dr) in best_pep]
        if len(obs_ops) < len(razor_ops):
            checked_partial = True
        bfs_ref = [bf_map[(o, dr)] for o in obs_ops]
        w_obs = [op_w_map.get(o, 0.0) ** 2 for o in obs_ops]
        abs_w = sum(op_w_map.get(o, 0.0) ** 2 for o in razor_ops if (o, dr) not in best_pep)
        s_max = max(best_pep[(o, dr)] for o in obs_ops)
        expected = twin.ref_laplace_bayes_pg(bfs_ref, len(razor_ops), weights=w_obs, absent_weight=abs_w) + 1e-7 * s_max
        assert abs(float(row["score"]) - expected) < 1e-12
    assert checked_partial


def test_strict_mgf_validation_and_valid_headers(tmp_path: Path) -> None:
    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nALGYVDSQGK\n", encoding="utf-8")

    bad_cases = {
        "missing_pepmass": "BEGIN IONS\nTITLE=a\nSCANS=1\nCHARGE=2+\n200.1 100\nEND IONS\n",
        "nonnum_pepmass": "BEGIN IONS\nTITLE=a\nPEPMASS=abc\n200.1 100\nEND IONS\n",
        "zero_pepmass": "BEGIN IONS\nTITLE=a\nPEPMASS=0.0\n200.1 100\nEND IONS\n",
        "neg_pepmass": "BEGIN IONS\nTITLE=a\nPEPMASS=-503.75\n200.1 100\nEND IONS\n",
        "trailing_pepmass": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75xyz\n200.1 100\nEND IONS\n",
        "bad_pepmass_int": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 nope\n200.1 100\nEND IONS\n",
        "bad_peak_int": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\n123 abc\nEND IONS\n",
        "bad_peak_words": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\nabc def\nEND IONS\n",
        "bad_peak_single": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\n123.45\nEND IONS\n",
        "bad_peak_neg_mz": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\n-10.0 100\nEND IONS\n",
        "bad_peak_neg_int": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\n200.1 -5.0\nEND IONS\n",
        "bad_peak_nan": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\nNaN 100\nEND IONS\n",
        "bad_peak_trail": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\n200.1 100 garbage\nEND IONS\n",
    }
    for name, content in bad_cases.items():
        mp = tmp_path / f"{name}.mgf"
        mp.write_text(content, encoding="utf-8")
        assert cli.main(["search", str(mp), "--fasta", str(fa), "--out", str(tmp_path / f"o_{name}")]) == 2, name

    good = tmp_path / "good_headers.mgf"
    good.write_text(
        "# top comment\n"
        "COM=global comment\n"
        "BEGIN IONS\n"
        "# inline comment\n"
        "TITLE=spec with = sign\n"
        "SCANS=7\n"
        "RTINSECONDS=120.5\n"
        "PEPMASS=503.75125 10000\n"
        "CHARGE=2+\n"
        "SEQ=ALGYVDSQGK\n"
        "COM=inner comment\n"
        "RAWSCANS=sn7\n"
        "200.1 100.0\n"
        "250.0 0.0\n"
        "300.2 50.5 1+\n"
        "END IONS\n",
        encoding="utf-8",
    )
    run = ext.read_mgf(str(good))
    assert run.n_spectra == 1
    mz, _ = run.spectrum_peaks(0)
    assert list(np.round(mz, 1)) == [200.1, 300.2]
    assert cli.main(["search", str(good), "--fasta", str(fa), "--out", str(tmp_path / "o_good")]) == 0


def test_design_tsv_requires_run_id(tmp_path: Path) -> None:
    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nALGYVDSQGK\n", encoding="utf-8")
    mgf = tmp_path / "tiny.mgf"
    _write_synthetic_mgf(mgf, 5, seed=3, plant_seq="ALGYVDSQGK")

    bad_des = tmp_path / "bad_design.tsv"
    bad_des.write_text("sample\tcondition\ntiny\tctrl\n", encoding="utf-8")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--design", str(bad_des), "--out", str(tmp_path / "ob")]) == 2
    with pytest.raises(ValueError, match="run_id"):
        cupella.search(mgf, fa, design=bad_des, threads=1)
    with pytest.raises(ValueError, match="run_id"):
        cupella.search(mgf, fa, design=pd.DataFrame({"sample": ["tiny"], "cond": ["A"]}), threads=1)

    ok_des = tmp_path / "ok_design.tsv"
    ok_des.write_text("run_id\tcondition\ntiny\tctrl\n", encoding="utf-8")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--design", str(ok_des), "--out", str(tmp_path / "oo")]) == 0
    res = cupella.search(mgf, fa, design=ok_des, threads=1)
    assert res.run_metadata.loc["tiny", "condition"] == "ctrl"


def test_label_free_dda_tie_break_invariance() -> None:
    import hashlib
    from cupella.engine import _label_free_dda_rerank_order

    # 1. Python top-K re-ranking: swapping target/decoy decoy_rank must not change the chosen sequence
    rng = np.random.default_rng(2027)
    aa = list("AGVLPFMW")
    n_spec = 400
    seqs, spec_idx, pair_id, dr_orig, dr_swap = [], [], [], [], []
    for s in range(n_spec):
        core = list(rng.choice(aa, size=6))
        t_seq = "G" + "".join(core) + "K"
        d_seq = "G" + "".join(reversed(core)) + "K"
        if d_seq == t_seq:
            d_seq = "G" + "".join(core[1:] + core[:1]) + "K"
        seqs.extend([t_seq, d_seq])
        spec_idx.extend([s, s])
        pair_id.extend([s, s])
        dr_orig.extend([0, 1])
        dr_swap.extend([1, 0])
    n = len(seqs)
    sh = np.array([int.from_bytes(hashlib.blake2b(x.encode("ascii"), digest_size=8).digest(), "little") for x in seqs], dtype=np.uint64)
    base_p2 = {
        "spec_idx": np.array(spec_idx, dtype=np.int32),
        "pair_id": np.array(pair_id, dtype=np.int32),
        "decoy_rank": np.array(dr_orig, dtype=np.int32),
        "charge": np.full(n, 2, dtype=np.int8),
        "isotope_err": np.zeros(n, dtype=np.int8),
        "n_mods": np.zeros(n, dtype=np.uint8),
        "mod_type0": np.zeros(n, dtype=np.uint8),
        "mod_pos0": np.full(n, -1, dtype=np.int8),
        "mod_type1": np.zeros(n, dtype=np.uint8),
        "mod_pos1": np.full(n, -1, dtype=np.int8),
        "calc_mass": np.full(n, 900.5, dtype=np.float64),
    }
    swap_p2 = dict(base_p2, decoy_rank=np.array(dr_swap, dtype=np.int32))
    sc_tied = np.full(n, 12.345, dtype=np.float64)
    o1 = _label_free_dda_rerank_order(base_p2, sh, seqs, sc_tied)
    o2 = _label_free_dda_rerank_order(swap_p2, sh, seqs, sc_tied)
    assert np.array_equal(o1, o2)
    winners_even = sum(1 for k in range(0, n, 2) if o1[k] % 2 == 0)
    assert 150 <= winners_even <= 250

    # 2. C++ search_dda: exact float-tied target vs paired decoy must not always favor decoy_rank=0
    heavy = list("WFMPVY")
    tied_pairs = []
    seen = set()
    for i in range(600):
        mid = list(rng.choice(heavy, size=4))
        t_seq = "GG" + "".join(mid) + "GK"
        if t_seq in seen:
            continue
        seen.add(t_seq)
        db = ext.build_digest_db([f"P{i}"], [t_seq], 6, 30, 0, 3, False, False, False, 0, True, False, 1)
        sidx, _, dr, _, _, _ = db.peptidoform_summary()
        all_s = db.all_sequences()
        d_match = None
        for si, r in zip(sidx.tolist(), dr.tolist()):
            if r > 0 and all_s[si].startswith("GG") and all_s[si].endswith("GK") and all_s[si] != t_seq:
                d_match = (all_s[si], r)
                break
        if d_match is None:
            continue
        pm = twin.MASS_H2O + sum(twin.AA[c] for c in t_seq)
        pmz = (pm + 2.0 * twin.MASS_PROTON) / 2.0
        b2 = 2.0 * twin.AA["G"] + twin.MASS_PROTON
        y2 = twin.AA["G"] + twin.AA["K"] + twin.MASS_H2O + twin.MASS_PROTON
        pks = sorted([(50.0, 100.0), (51.0, 100.0), (52.0, 100.0), (53.0, 100.0), (b2, 5000.0), (y2, 5000.0)])
        run = ext.from_arrays(
            np.array([0, len(pks)], dtype=np.int64),
            np.array([x[0] for x in pks], dtype=np.float64),
            np.array([x[1] for x in pks], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([2], dtype=np.uint8),
            np.array([10.0], dtype=np.float32),
            np.array([pmz], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([2], dtype=np.int32),
        )
        hits = ext.search_dda(run, db, 10.0, 0.0, 10.0, 0.001, 0.0, 0.0, 0, 0, 2, 2, 5, True, False, 1, 0.0, 0.0, 0.0, (0, 0, 0, 0), 0, False)
        if len(hits["rank"]) >= 2:
            c0, c1 = float(hits["comb_score"][0]), float(hits["comb_score"][1])
            if (
                c0 == c1
                and float(hits["xcorr_z"][0]) == float(hits["xcorr_z"][1])
                and float(hits["hyperscore"][0]) == float(hits["hyperscore"][1])
                and float(hits["poisson_ll"][0]) == float(hits["poisson_ll"][1])
                and (int(hits["decoy_rank"][0]) == 0 or int(hits["decoy_rank"][1]) == 0)
            ):
                tied_pairs.append(int(hits["decoy_rank"][0]) == 0)
        if len(tied_pairs) >= 40:
            break
    assert len(tied_pairs) >= 30, f"Only found {len(tied_pairs)} exact-tied pairs"
    n_t_win = sum(tied_pairs)
    assert 0 < n_t_win < len(tied_pairs), f"Expected mixed tie-break, got {n_t_win}/{len(tied_pairs)} target wins"


def test_quantify_dia_proteins_multi_run_top6() -> None:
    import pandas as pd
    from cupella import engine

    df = pd.DataFrame({
        "is_target": [True, True, True, True],
        "precursor_q": [0.001, 0.001, 0.001, 0.001],
        "protein_q": [0.001, 0.001, 0.001, 0.001],
        "prec_idx": [0, 0, 1, 1],
        "run_idx": [0, 1, 0, 1],
        "run_id": ["r0", "r1", "r0", "r1"],
        "protein_group": ["P1", "P1", "P2", "P2"],
        **{f"fa_{i}": [100.0, 200.0, 100.0, 100.0] if i < 6 else [99999.0, 1.0, 1.0, 99999.0] for i in range(12)},
    })
    pm, cm, _ = engine._quantify_dia_proteins(df, ["r0", "r1"], 0.01)
    assert pm.shape == (2, 2) and cm.shape == (2, 2)
    lfc = pm["r1"] - pm["r0"]
    assert abs((lfc["P1"] - lfc["P2"]) - 1.0) < 1e-6


def test_compete_dia_fragments_cpp_determinism_and_pair_symmetry() -> None:
    from cupella import _cupella_ext as ext

    rng = np.random.default_rng(77)
    n = 400
    scores = rng.normal(0.0, 2.0, size=n)
    scores[0] = 20.0
    scores[1] = 18.0
    scores[2] = 17.0
    prec_idx = np.arange(n, dtype=np.int32)
    pair_id = np.arange(n, dtype=np.int32); pair_id[1] = 0
    decoy_rank = np.zeros(n, dtype=np.int32); decoy_rank[1] = 1
    run_idx = np.zeros(n, dtype=np.int32)
    strip_idx = np.zeros(n, dtype=np.int32)
    rt_apex = np.full(n, 10.0, dtype=np.float32)
    fa = np.ones((n, 6), dtype=np.float64) * 1000.0
    foff = np.arange(0, (n + 1) * 6, 6, dtype=np.int64)
    fmz = rng.uniform(300.0, 1200.0, size=n * 6)
    fmz[6:12] = fmz[0:6]; fmz[12:18] = fmz[0:6]
    tol_ppm = np.array([15.0], dtype=np.float64)
    rt_tol = np.array([0.2], dtype=np.float64)
    o1 = np.asarray(ext.compete_dia_fragments(scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx, rt_apex, fa, foff, fmz, tol_ppm, rt_tol, -10.0, float(scores.min()), 20.0, 2, 1))
    o4 = np.asarray(ext.compete_dia_fragments(scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx, rt_apex, fa, foff, fmz, tol_ppm, rt_tol, -10.0, float(scores.min()), 20.0, 2, 4))
    assert np.array_equal(o1, o4)
    assert o1[0] == 20.0 and o1[1] == 18.0
    assert o1[2] < float(scores.min())


def test_cross_run_tail_alignment_monotone_and_heavy_tail() -> None:
    from cupella import engine

    rng = np.random.default_rng(13)
    n_p = 2000
    pid, ist = np.repeat(np.arange(n_p, dtype=np.int32), 4), np.tile([True, False, False, False], n_p)
    narrow, wide = (engine._odds_without_a_law(rng.normal(0.0, spread, size=4 * n_p), ist, pid) for spread in (1.0, 10.0))
    assert abs(float(np.quantile(narrow[~ist], 0.99)) - float(np.quantile(wide[~ist], 0.99))) < 0.25


def test_no_median_length_digest_cliff(tmp_path: Path) -> None:
    # True end-to-end cupella.search at FASTA median lengths 27, 28, 29, and 35:
    # embedded tryptic ALGYVDSQGK MUST be identified on scan 1 at every median length (no cutoff at 28),
    # and an intact 10-mer non-K/R peptide ALGYVDSQGA MUST also be identified end-to-end.
    mgf = tmp_path / "planted_tryptic.mgf"
    _write_synthetic_mgf(mgf, 5, seed=17, plant_seq="ALGYVDSQGK")
    for pad_len in (27, 28, 29, 35):
        fa = tmp_path / f"med_{pad_len}.fasta"
        lines = [f">P{i}\n{'A' * (pad_len - 1)}K\n" for i in range(40)]
        lines.append(">PTGT\nMAAAAKALGYVDSQGKAAAAK\n")
        fa.write_text("".join(lines), encoding="utf-8")
        res = cupella.search(mgf, fa, threads=2)
        s1 = res.psms[res.psms["scan_num"] == 1]
        assert not s1.empty and str(s1.iloc[0]["sequence"]) == "ALGYVDSQGK", f"Missed ALGYVDSQGK at median {pad_len}"

    # Intact 10-mer non-K/R peptide end-to-end
    mgf_nr = tmp_path / "planted_nonkr.mgf"
    _write_synthetic_mgf(mgf_nr, 5, seed=19, plant_seq="ALGYVDSQGA")
    fa_nr = tmp_path / "nonkr.fasta"
    fa_nr.write_text(">SYN\nALGYVDSQGA\n>PAD\nMAAAAKVLSPADKTNVKAAAAK\n", encoding="utf-8")
    res_nr = cupella.search(mgf_nr, fa_nr, threads=2)
    s1_nr = res_nr.psms[res_nr.psms["scan_num"] == 1]
    assert not s1_nr.empty and str(s1_nr.iloc[0]["sequence"]) == "ALGYVDSQGA"


def test_zero_hit_tsvs_readable_by_pandas(tmp_path: Path) -> None:
    import pandas as pd
    from cupella import cli

    fa = tmp_path / "t.fasta"; fa.write_text(">P1\nALGYVDSQGK\n")
    mgf = tmp_path / "null.mgf"
    mgf.write_text("BEGIN IONS\nTITLE=s1\nSCANS=1\nRTINSECONDS=30\nPEPMASS=999.9999 1000\nCHARGE=2+\n250.1 100\nEND IONS\n")
    out = tmp_path / "out"
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(out), "--h5ad"]) == 0
    for fn in ("psms.tsv", "peptides.tsv", "proteins.tsv", "ptm_sites.tsv", "protein_matrix.tsv", "run_metadata.tsv"):
        df = pd.read_csv(out / fn, sep="\t")
        assert len(df.columns) >= 1, f"{fn} has no header columns"
    pm = pd.read_csv(out / "protein_matrix.tsv", sep="\t")
    assert pm.columns[0] == "protein_group" and "null" in pm.columns


def test_flr_argument_sets_passes_flr() -> None:
    from cupella import ptm

    recs = []
    for i, dll in enumerate([20.0, 12.0, 2.5, 0.5, 0.1]):
        recs.append({
            "row": {"run_id": "r1", "scan_num": i + 1, "sequence": "ASATAGK", "is_target": True, "spectrum_q": 0.0},
            "sites": np.array([[1], [3]]),
            "score": np.array([dll, 0.0]),
            "prob": np.array([1.0, math.exp(-dll)]) / (1.0 + math.exp(-dll)),
            "own_seen": np.array([2, 0]), "own": np.array([4, 4]),
        })
    r_tight = ptm.finalize_phospho_localization(recs, fdr=0.01, flr=0.01)
    r_loose = ptm.finalize_phospho_localization(recs, fdr=0.01, flr=0.50)
    assert sum(1 for x in r_loose if x["passes_flr"]) > sum(1 for x in r_tight if x["passes_flr"])


def test_mgf_rejects_hex_pepmass(tmp_path: Path) -> None:
    from cupella import cli

    fa = tmp_path / "t.fasta"; fa.write_text(">P1\nALGYVDSQGK\n")
    cases = {
        "pm_0x": "BEGIN IONS\nTITLE=h\nPEPMASS=0x1F4\nCHARGE=2+\n200.1 100\nEND IONS\n",
        "pm_0X": "BEGIN IONS\nTITLE=h\nPEPMASS=0X1F4\nCHARGE=2+\n200.1 100\nEND IONS\n",
        "pm_plus0x": "BEGIN IONS\nTITLE=h\nPEPMASS=+0x1F4\nCHARGE=2+\n200.1 100\nEND IONS\n",
        "pm_minus0x": "BEGIN IONS\nTITLE=h\nPEPMASS=-0x1F4\nCHARGE=2+\n200.1 100\nEND IONS\n",
        "pm_int_0x": "BEGIN IONS\nTITLE=h\nPEPMASS=503.75 0x10\nCHARGE=2+\n200.1 100\nEND IONS\n",
        "pm_int_plus0x": "BEGIN IONS\nTITLE=h\nPEPMASS=503.75 +0x10\nCHARGE=2+\n200.1 100\nEND IONS\n",
        "pk_mz_0x": "BEGIN IONS\nTITLE=h\nPEPMASS=503.75\nCHARGE=2+\n0x1F4 100\nEND IONS\n",
        "pk_mz_plus0x": "BEGIN IONS\nTITLE=h\nPEPMASS=503.75\nCHARGE=2+\n+0x1F4 100\nEND IONS\n",
        "pk_mz_minus0x": "BEGIN IONS\nTITLE=h\nPEPMASS=503.75\nCHARGE=2+\n-0x1F4 100\nEND IONS\n",
        "pk_int_0x": "BEGIN IONS\nTITLE=h\nPEPMASS=503.75\nCHARGE=2+\n100 0x10\nEND IONS\n",
        "pk_int_plus0x": "BEGIN IONS\nTITLE=h\nPEPMASS=503.75\nCHARGE=2+\n100 +0x10\nEND IONS\n",
        "pk_int_0X": "BEGIN IONS\nTITLE=h\nPEPMASS=503.75\nCHARGE=2+\n100 0X10\nEND IONS\n",
    }
    for name, body in cases.items():
        mgf = tmp_path / f"{name}.mgf"
        mgf.write_text(body, encoding="utf-8")
        assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(tmp_path / f"o_{name}")]) == 2, name


def test_cpp20_hgb_nonlinear_finite() -> None:
    rng = np.random.default_rng(2028)
    n, d = 600, 12
    X = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
    y = np.zeros(n, dtype=np.float32)
    y[:200] = 1.0
    X[:200, 0] += 1.8
    X[:200, 1] += np.where(X[:200, 2] > 0.0, 1.5, -1.5)
    tr_idx = np.concatenate([np.arange(0, 150), np.arange(200, 500)]).astype(np.int32)
    va_idx = np.concatenate([np.arange(150, 200), np.arange(500, 600)]).astype(np.int32)
    xd = np.empty((n, 0), dtype=np.float32)
    cm = np.arange(d, dtype=np.int32)
    t1 = ext.fit_hgb_indexed_cpp(X, xd, tr_idx, y[tr_idx], cm, 40, 0.1, 10.0, 5, 31, 20, 42, 1)
    t4 = ext.fit_hgb_indexed_cpp(X, xd, tr_idx, y[tr_idx], cm, 40, 0.1, 10.0, 5, 31, 20, 42, 4)
    s1 = ext.score_hgb_trees_indexed(X, xd, va_idx, *t1, 1)
    s4 = ext.score_hgb_trees_indexed(X, xd, va_idx, *t4, 4)
    assert np.all(np.isfinite(s1)) and np.array_equal(s1, s4)
    assert float(np.mean(s1[:50])) > float(np.mean(s1[50:]))

def test_sequence_hash_cv_fold_stability() -> None:
    base_names = [f"B{i}" for i in range(6)]
    base_seqs = [
        "MALGYVDSQGKR", "VLSPADKTNVK", "LHVDPENFR",
        "AAWGKVGAHAGEYGAEALER", "MPEPTIDEK", "FTGVVDSK",
    ]
    # Insert 50 extra FASTA entries (including lexicographically earlier/tiny ones that shift pair_id)
    rng = np.random.default_rng(314)
    aa = list("ACDEFGHKLMNPQRSTVWY")
    extra_names = [f"A_EXTRA_{i:02d}" for i in range(50)]
    extra_seqs = ["A" + "".join(rng.choice(aa, size=int(rng.integers(7, 20)))) + "K" for _ in range(50)]

    db1 = ext.build_digest_db(base_names, base_seqs, 7, 35, 1, 3, False, False, False, 0, True, True, 2)
    db2 = ext.build_digest_db(base_names + extra_names, base_seqs + extra_seqs, 7, 35, 1, 3, False, False, False, 0, True, True, 2)
    assert db2.n_pairs > db1.n_pairs + 40

    def fold_map(db: ext.DigestDB) -> dict[str, int]:
        sidx, _, dr, op, _, _ = db.peptidoform_summary()
        u_op, inv = np.unique(op, return_inverse=True)
        ils = db.get_target_peps_il(u_op.tolist())
        gids = fdr.sequence_cv_group_ids(ils)
        # Verify exact bit parity with _splitmix64_str
        for s_v, g_v in zip(ils, gids.tolist()):
            assert int(g_v) == _splitmix64_str(s_v)
        folds = fdr.assign_group_folds(gids[inv], n_folds=3)
        out: dict[str, int] = {}
        for o_i, f_i in zip(inv.tolist(), folds.tolist()):
            il = ils[o_i]
            # Target and all 3 paired decoys MUST land in the identical fold
            if il in out:
                assert out[il] == f_i
            else:
                out[il] = f_i
        return out

    fm1 = fold_map(db1)
    fm2 = fold_map(db2)
    assert len(fm1) >= 6
    for il, fl in fm1.items():
        assert fm2[il] == fl, f"CV fold shifted for {il} after inserting 50 extra FASTA entries"
    # I/L equivalence
    g_il = fdr.sequence_cv_group_ids(["ALGYVDSQGK", "AIGYVDSQGK".replace("I", "L")])
    assert int(g_il[0]) == int(g_il[1])


def _write_synthetic_dia_mzml(path: Path, spectra: list[tuple[int, int, float, float, float, np.ndarray, np.ndarray]]) -> None:
    import base64
    import zlib

    def _enc(arr: np.ndarray) -> str:
        return base64.b64encode(zlib.compress(arr.tobytes())).decode("ascii")

    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<mzML version="1.1.0">',
        '  <run id="syn">',
        f'    <spectrumList count="{len(spectra)}">',
    ]
    for idx, (scan_num, ms_level, rt_min, iso_lo, iso_hi, mz_a, int_a) in enumerate(spectra):
        mz64 = np.ascontiguousarray(mz_a, dtype="<f8")
        in32 = np.ascontiguousarray(int_a, dtype="<f4")
        lines.append(f'      <spectrum index="{idx}" id="scan={scan_num}" defaultArrayLength="{mz64.size}">')
        lines.append(f'        <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{ms_level}"/>')
        lines.append(f'        <scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt_min:.5f}" unitAccession="UO:0000031"/></scan></scanList>')
        if ms_level == 2:
            mid = 0.5 * (iso_lo + iso_hi)
            half = 0.5 * (iso_hi - iso_lo)
            lines.append('        <precursorList count="1"><precursor><isolationWindow>')
            lines.append(f'          <cvParam cvRef="MS" accession="MS:1000827" value="{mid:.4f}"/>')
            lines.append(f'          <cvParam cvRef="MS" accession="MS:1000828" value="{half:.4f}"/>')
            lines.append(f'          <cvParam cvRef="MS" accession="MS:1000829" value="{half:.4f}"/>')
            lines.append('        </isolationWindow></precursor></precursorList>')
        lines.append('        <binaryDataArrayList count="2">')
        lines.append('          <binaryDataArray><cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/><cvParam accession="MS:1000514"/>'
                     f'<binary>{_enc(mz64)}</binary></binaryDataArray>')
        lines.append('          <binaryDataArray><cvParam accession="MS:1000521"/><cvParam accession="MS:1000574"/><cvParam accession="MS:1000515"/>'
                     f'<binary>{_enc(in32)}</binary></binaryDataArray>')
        lines.append('        </binaryDataArrayList>')
        lines.append('      </spectrum>')
    lines.extend(['    </spectrumList>', '  </run>', '</mzML>'])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_dia_phospho_localization_end_to_end(tmp_path: Path) -> None:
    # Plant 45 distinct ambiguous phosphopeptides (each has 2-3 S/T sites, 1 true site) into a synthetic DIA mzML
    # (1 isolation window [450, 900], 110 MS1+MS2 cycles) and verify exact site recovery, passes_flr, and 1t==4t determinism.
    rng = np.random.default_rng(777)
    pool_aa = list("AGVLPDENQFW")
    m_phos = 79.96633089
    m_h2o = twin.MASS_H2O
    m_h = twin.MASS_PROTON
    n_peps = 45
    n_cycles = 400
    peps: list[tuple[str, int, str, float, float]] = []  # (seq, true_pos, mod_seq, pmz, rt_apex)
    seen_il: set[str] = set()
    for i in range(n_peps):
        while True:
            core = list(rng.choice(pool_aa, size=10))
            core[2] = "S"
            core[6] = "T"
            if i % 3 == 0:
                core[8] = "S"
            seq = "G" + "".join(core) + "K"
            il = seq.replace("I", "L")
            if il not in seen_il:
                seen_il.add(il)
                break
        true_pos = 3 if (i % 2 == 0) else 7
        mod_seq = seq[: true_pos + 1] + "(UniMod:21)" + seq[true_pos + 1 :]
        nm = m_h2o + sum(twin.AA[c] for c in seq) + m_phos
        pmz = (nm + 2.0 * m_h) / 2.0
        assert 455.0 <= pmz <= 895.0
        rt_ap = 0.5 + i * 0.4
        peps.append((seq, true_pos, mod_seq, pmz, rt_ap))

    def _by_ions(seq: str, ppos: int) -> list[tuple[str, int, float, float]]:
        L = len(seq)
        pref = 0.0
        tot = sum(twin.AA[c] for c in seq) + m_phos
        out = []
        for k in range(L):
            pref += twin.AA[seq[k]] + (m_phos if k == ppos else 0.0)
            if 1 <= k <= L - 2:
                bmz = pref + m_h
                ymz = (tot - pref) + m_h2o + m_h
                out.append(("b", k + 1, bmz, 0.5 + 0.04 * k))
                out.append(("y", L - 1 - k, ymz, 0.9 + 0.05 * (L - 1 - k)))
        return out

    # Build SpectralLibrary (1 target + 3 shuffled decoys per phosphopeptide)
    pmz_l, z_l, irt_l, pid_l, dr_l = [], [], [], [], []
    pseq_l, mseq_l, prot_l = [], [], []
    foff_l = [0]
    fmz_l, fint_l = [], []
    for i, (seq, tpos, mseq, pmz, rt_ap) in enumerate(peps):
        ions = _by_ions(seq, tpos)
        ions_top = sorted([x for x in ions if 200.0 <= x[2] <= 1800.0], key=lambda x: -x[3])[:10]
        # Target
        pmz_l.append(pmz); z_l.append(2); irt_l.append(rt_ap * 2.0); pid_l.append(i); dr_l.append(0)
        pseq_l.append(seq); mseq_l.append(mseq); prot_l.append(f"P{i:03d}")
        for _, _, fm, fw in ions_top:
            fmz_l.append(fm); fint_l.append(fw)
        foff_l.append(len(fmz_l))
        # 3 paired decoys with mass-identical shuffled interior
        for dr in (1, 2, 3):
            mid = list(seq[:-1])
            rng.shuffle(mid)
            dseq = "".join(mid) + seq[-1]
            dp = dseq.index("S")
            dions = _by_ions(dseq, dp)
            dtop = sorted([x for x in dions if 200.0 <= x[2] <= 1800.0], key=lambda x: -x[3])[:10]
            pmz_l.append(pmz); z_l.append(2); irt_l.append(rt_ap * 2.0); pid_l.append(i); dr_l.append(dr)
            pseq_l.append(dseq); mseq_l.append(f"DECOY_{dr}_{dseq}"); prot_l.append(f"DECOY_{dr}|P{i:03d}")
            for _, _, fm, fw in dtop:
                fmz_l.append(fm); fint_l.append(fw)
            foff_l.append(len(fmz_l))

    lib = library.SpectralLibrary(
        n_prec=len(pmz_l), n_decoys_per_target=3,
        precursor_mz=np.array(pmz_l, dtype=np.float64),
        charge=np.array(z_l, dtype=np.int32),
        irt=np.array(irt_l, dtype=np.float64),
        pair_id=np.array(pid_l, dtype=np.int32),
        decoy_rank=np.array(dr_l, dtype=np.int32),
        pep_seq=pseq_l, mod_seq=mseq_l, proteins=prot_l,
        frag_offsets=np.array(foff_l, dtype=np.int64),
        frag_mz=np.array(fmz_l, dtype=np.float64),
        frag_int=np.array(fint_l, dtype=np.float32),
    )

    # Emit synthetic MS1 + MS2 DIA mzML with Gaussian elution (sigma = 0.7 min, 1 cycle = 1.0 min)
    spectra = []
    scan = 1
    pep_ions_all = [_by_ions(s, tp) for s, tp, _, _, _ in peps]
    for cyc in range(n_cycles):
        rt = float(cyc) * 0.05
        m1_mz, m1_in = [300.0, 950.0], [50.0, 50.0]
        m2_mz = rng.uniform(180.0, 1750.0, size=25).tolist()
        m2_in = rng.uniform(10.0, 40.0, size=25).tolist()
        for i, (seq, tpos, _, pmz, rt_ap) in enumerate(peps):
            if abs(rt - rt_ap) <= 0.30:
                g = math.exp(-0.5 * ((rt - rt_ap) / 0.06) ** 2)
                m1_mz.extend([pmz, pmz + 1.0033548 / 2.0])
                m1_in.extend([1e5 * g, 6e4 * g])
                for _, _, fm, fw in pep_ions_all[i]:
                    m2_mz.append(fm)
                    m2_in.append(5e4 * fw * g)
        o1 = np.argsort(m1_mz)
        spectra.append((scan, 1, rt, 0.0, 0.0, np.asarray(m1_mz)[o1], np.asarray(m1_in)[o1]))
        scan += 1
        o2 = np.argsort(m2_mz)
        spectra.append((scan, 2, rt + 0.002, 450.0, 900.0, np.asarray(m2_mz)[o2], np.asarray(m2_in)[o2]))
        scan += 1

    mzml = tmp_path / "syn_diaphos.mzML"
    _write_synthetic_dia_mzml(mzml, spectra)

    r1 = cupella.search(mzml, library=lib, modifications=["Phospho@STY"], fdr=0.05, flr=0.05, threads=1)
    r4 = cupella.search(mzml, library=lib, modifications=["Phospho@STY"], fdr=0.05, flr=0.05, threads=4)
    assert r1.mode == "dia" and not r1.ptm_sites.empty
    gt = {seq: [tpos + 1] for seq, tpos, _, _, _ in peps}
    sub = r1.ptm_sites[r1.ptm_sites["is_target"] & (r1.ptm_sites["n_isomers"] >= 2)]
    assert len(sub) >= 30
    correct = sum(1 for _, row in sub.iterrows() if sorted(row["localized_sites_1based"]) == gt[str(row["sequence"])])
    assert correct / len(sub) >= 0.90, f"Low DIA-PTM site accuracy: {correct}/{len(sub)}"
    assert int(sub["passes_flr"].sum()) >= 25
    # 1t == 4t byte-identical determinism on localized probabilities & sites
    p1 = r1.ptm_sites.sort_values(["scan_num", "sequence", "charge"]).reset_index(drop=True)
    p4 = r4.ptm_sites.sort_values(["scan_num", "sequence", "charge"]).reset_index(drop=True)
    assert np.array_equal(p1["site_prob"].to_numpy(), p4["site_prob"].to_numpy())
    assert p1["localized_sites_1based"].tolist() == p4["localized_sites_1based"].tolist()

    # Also verify automatic phospho localization when modifications=None (inferred from library.mod_seq) at fdr=0.01/flr=0.01
    ra = cupella.search(mzml, library=lib, fdr=0.01, flr=0.01, threads=2)
    assert not ra.ptm_sites.empty and int(ra.ptm_sites["passes_flr"].sum()) >= 25
    # And with pAla decoy enabled, is_pala_decoy column works cleanly and decoy calls stay tiny
    rp = cupella.search(mzml, library=lib, modifications=["Phospho@STY", "pAla"], fdr=0.05, flr=0.05, threads=2)
    assert not rp.ptm_sites.empty and int(rp.ptm_sites["is_pala_decoy"].sum()) <= 3
    # Flip library mod_seq site annotation to the WRONG isomer while keeping planted spectrum ions unchanged:
    # localization must still recover the TRUE planted site strictly from the apex MS2 spectrum!
    flipped_mseq = list(mseq_l)
    for i, (seq, tpos, _, _, _) in enumerate(peps):
        wrong_pos = 7 if tpos == 3 else 3
        flipped_mseq[i * 4] = seq[: wrong_pos + 1] + "[Phospho]" + seq[wrong_pos + 1 :]
    lib_flip = library.SpectralLibrary(
        n_prec=lib.n_prec, n_decoys_per_target=lib.n_decoys_per_target,
        precursor_mz=lib.precursor_mz, charge=lib.charge, irt=lib.irt,
        pair_id=lib.pair_id, decoy_rank=lib.decoy_rank,
        pep_seq=lib.pep_seq, mod_seq=flipped_mseq, proteins=lib.proteins,
        frag_offsets=lib.frag_offsets, frag_mz=lib.frag_mz, frag_int=lib.frag_int,
    )
    rf = cupella.search(mzml, library=lib_flip, fdr=0.05, flr=0.05, threads=2)
    sub_f = rf.ptm_sites[rf.ptm_sites["is_target"] & (rf.ptm_sites["n_isomers"] >= 2)]
    assert len(sub_f) >= 30
    corr_f = sum(1 for _, row in sub_f.iterrows() if sorted(row["localized_sites_1based"]) == gt[str(row["sequence"])])
    assert corr_f / len(sub_f) >= 0.90, f"DIA-PTM relied on library annotation instead of spectrum: {corr_f}/{len(sub_f)}"
    # Verify parse_mod_seq_phospho handles UniMod, bracket, numeric mass, Ox, Carbamidomethyl
    sq, kp, fp, fm, hc = ptm.parse_mod_seq_phospho("_AC(UniMod:4)M(UniMod:35)S[+79.9663]T(Phospho)K_")
    assert sq == "ACMSTK" and kp == [3, 4] and fp == [2] and len(fm) == 1 and abs(fm[0] - 15.9949146) < 1e-4 and hc


def test_empty_dia_schema_has_precursor_q() -> None:
    from cupella import engine

    ed = engine._empty_result("dia", [{"run_id": "r1", "file": "r1.mzML", "mode": "dia", "n_spectra": 0}], {})
    assert "precursor_q" in ed.psms.columns and "spectrum_q" in ed.psms.columns
    assert "protein_group" in ed.psms.columns and "mod_sequence" in ed.psms.columns
    ea = engine._empty_result("dda", [], {})
    assert "spectrum_q" in ea.psms.columns and "precursor_q" not in ea.psms.columns


def test_mmap_tsv_loader_shuffled_parity_and_determinism(tmp_path: Path) -> None:
    rows = [
        "_PEPTIDEK_\t2\t10.5\t464.7\t500.2\t0.5\tP1\ty\t4\t1\t0",
        "_ALGYVK_\t2\t5.0\t325.2\t300.1\t0.8\tP2;P3\tb\t3\t1\t0",
        "_PEPTIDEK_\t2\t10.5\t464.7\t600.3\t1.0\tP1\ty\t5\t1\t0",
        "_PEPTIDEK_\t2\t10.5\t464.7\t400.1\t0.5\tP1\ty\t3\t1\t0",
        "_PEPTIDEK_\t2\t10.5\t464.7\t700.4\t0.2\tP1\ty\t6\t1\t0",
        "_DECPEP_\t2\t1.0\t400.0\t200.0\t1.0\tP9\ty\t2\t1\t1",
        "_ALGYVK_\t2\t5.0\t325.2\t400.2\t1.0\tP2;P3\ty\t4\t1\t0",
        "_ALGYVK_\t2\t5.0\t325.2\t250.0\t0.3\tP2;P3\tb\t2\t1\t0",
        "_ALGYVK_\t10\t5.0\t100.0\t250.0\t0.3\tP2\tb\t2\t1\t0",
        "_ALGYVK_\t10\t5.0\t100.0\t300.0\t0.9\tP2\ty\t3\t1\t0",
        "_ALGYVK_\t10\t5.0\t100.0\t350.0\t0.5\tP2\ty\t4\t1\t0",
    ]
    hdr = "ModifiedPeptide\tPrecursorCharge\tRT\tPrecursorMz\tProductMz\tLibraryIntensity\tProteinId\tFragmentType\tFragmentNumber\tFragmentCharge\tDecoy"
    tp1 = tmp_path / "orig.tsv"
    tp2 = tmp_path / "shuf.tsv"
    tpq = tmp_path / "quoted.tsv"
    tp1.write_text("\n".join([hdr, *rows]) + "\n", encoding="utf-8")
    rng = np.random.default_rng(7)
    shuf = [rows[i] for i in rng.permutation(len(rows))]
    tp2.write_text("\n".join([hdr, *shuf]) + "\n", encoding="utf-8")
    tpq.write_text(tp1.read_text(encoding="utf-8").replace("_ALGYVK_", '"_ALGYVK_"'), encoding="utf-8")

    l1 = library.load_tsv_library(tp1, 3, 3, 1)
    l4 = library.load_tsv_library(tp1, 3, 3, 4)
    ls = library.load_tsv_library(tp2, 3, 3, 4)
    lq = library.load_tsv_library(tpq, 3, 3, 2)
    orig_mm = ext.load_tsv_library_mmap
    ext.load_tsv_library_mmap = lambda *a, **kw: None
    try:
        lpy = library.load_tsv_library(tp1, 3, 3, 4)
    finally:
        ext.load_tsv_library_mmap = orig_mm

    for cand in (l4, ls, lq, lpy):
        assert cand.n_prec == l1.n_prec and l1.n_prec > 0
        assert cand.pep_seq == l1.pep_seq and cand.mod_seq == l1.mod_seq and cand.proteins == l1.proteins
        assert np.array_equal(cand.precursor_mz, l1.precursor_mz)
        assert np.array_equal(cand.charge, l1.charge)
        assert np.array_equal(cand.irt, l1.irt)
        assert np.array_equal(cand.frag_offsets, l1.frag_offsets)
        assert np.array_equal(cand.frag_mz, l1.frag_mz)
        assert np.array_equal(cand.frag_int, l1.frag_int)


def test_fast_dia_kernels_exact_parity_and_determinism() -> None:
    from cupella import engine

    rng = np.random.default_rng(2028)
    # Dense Multi-Knockoff+ & collapse parity with exact ties
    for m in (1, 3):
        G = 250
        sc = rng.normal(size=G * (m + 1))
        sc[:12] = sc[12:24]
        pid = np.repeat(np.arange(G, dtype=np.int64), m + 1)
        ist = np.zeros(G * (m + 1), dtype=bool)
        ist[:: (m + 1)] = True
        keep = rng.random(sc.size) > 0.1
        q1, w1 = fdr.multi_knockoff_qvalues(sc[keep], ist[keep], pid[keep], m)
        q2, w2 = ext.multi_knockoff_paired_dense(sc[keep], ist[keep].astype(np.uint8), pid[keep], G + 5, m)
        assert np.array_equal(q1, q2) and np.array_equal(w1, w2)

        n = 3000
        pid2 = rng.integers(0, G, size=n, dtype=np.int64)
        dr2 = rng.integers(0, m + 1, size=n, dtype=np.int64)
        ek2 = pid2 * (m + 1) + dr2
        sc2 = np.round(rng.normal(size=n), 2)
        cq1, cb1 = fdr.collapse_and_fdr(sc2, dr2 == 0, pid2, ek2, m)
        cq2, cb2 = ext.collapse_and_mk_q_dense(sc2, (dr2 == 0).astype(np.uint8), pid2, ek2, G * (m + 1), G, m)
        assert np.array_equal(cq1, cq2) and np.array_equal(cb1, cb2)

    # Contiguous best-peak parity
    ek = np.repeat(np.arange(400, dtype=np.int64), rng.integers(1, 5, size=400))
    sc_b = rng.normal(size=ek.size)
    sc_b[:10] = 2.5
    pr_b = rng.integers(0, 4, size=ek.size, dtype=np.int32)
    sel = np.flatnonzero(rng.random(ek.size) > 0.2).astype(np.int32)
    assert np.array_equal(
        engine._best_peak_indices(sel, sc_b, pr_b, ek, contiguous=False),
        engine._best_peak_indices(sel, sc_b, pr_b, ek, contiguous=True),
    )

    # predict_dia_rt parity
    xk = np.linspace(-5.0, 90.0, 64)
    yk = np.sort(rng.uniform(0.0, 100.0, 64))
    irt = rng.uniform(-10.0, 100.0, 2000)
    F = rng.normal(size=(2000, 26))
    mu = F.mean(0); inv_sd = 1.0 / F.std(0); beta = rng.normal(size=26); bias = -0.3
    ref_rt = np.clip(np.interp(irt, xk, yk) + np.clip((F - mu) * inv_sd, -8.0, 8.0) @ beta + bias, 0.0, 100.0)
    got_rt = ext.predict_dia_rt(irt, xk, yk, F, mu, inv_sd, beta, bias, 0.0, 100.0, 4)
    assert np.max(np.abs(got_rt - ref_rt)) < 1e-12

    # Batch interference-weighted precursor quant parity
    Fb = rng.exponential(500.0, size=(200, 4, 6))
    Fb[rng.random(Fb.shape) < 0.2] = 0.0
    Fb[0] = 0.0
    ref_q = np.vstack([quant.interference_weighted_precursor_quant(Fb[i])[0] for i in range(200)])
    got_q = ext.interference_weighted_precursor_quant_batch(Fb, 4)
    assert np.array_equal(np.isnan(ref_q), np.isnan(got_q))
    ok = np.isfinite(ref_q)
    assert np.allclose(ref_q[ok], got_q[ok], rtol=1e-12, atol=1e-12)

    # Built-in C++20 HistGBDT fit + compact tree evaluator 1t == 4t parity (zero scikit-learn)
    Xb = rng.normal(size=(1500, 20)).astype(np.float32)
    Xd = rng.normal(size=(1500, 5)).astype(np.float32)
    Xb[3, 4] = np.nan
    y = (Xb[:, 0] - Xd[:, 1] > 0).astype(np.float32)
    idx = np.arange(1500, dtype=np.int32)
    cm = np.arange(25, dtype=np.int32)
    tr1 = ext.fit_hgb_indexed_cpp(Xb, Xd, idx, y, cm, 15, 0.05, 10.0, 4, 15, 20, 3, 1)
    tr4 = ext.fit_hgb_indexed_cpp(Xb, Xd, idx, y, cm, 15, 0.05, 10.0, 4, 15, 20, 3, 4)
    g1 = engine._score_hgb_indexed(None, tr1, Xb, Xd, idx, 1)
    g4 = engine._score_hgb_indexed(None, tr4, Xb, Xd, idx, 4)
    assert np.array_equal(g1, g4)


def test_spectrum_order_and_peak_order_shuffle_invariance(tmp_path: Path) -> None:
    """Shuffling MS2 spectrum order and peak order inside MGF gives identical PSMs."""
    fa = tmp_path / "t.fasta"
    fa.write_text(">P1\nMALGYVDSQGKR\n>P2\nVLSPADKTNVK\n>P3\nLHVDPENFR\n", encoding="utf-8")
    mgf1 = tmp_path / "s1.mgf"
    _write_synthetic_mgf(mgf1, 60, seed=19, plant_seq="ALGYVDSQGK")
    blocks, cur = [], []
    for ln in mgf1.read_text(encoding="utf-8").splitlines():
        if ln == "BEGIN IONS":
            cur = [ln]
        elif ln == "END IONS":
            cur.append(ln); blocks.append(cur)
        else:
            cur.append(ln)
    rng = np.random.default_rng(101)
    shuf_lines = []
    for idx in rng.permutation(len(blocks)):
        hdr, pks, ftr = [], [], []
        for ln in blocks[idx]:
            if ln == "BEGIN IONS" or "=" in ln: hdr.append(ln)
            elif ln == "END IONS": ftr.append(ln)
            elif ln.strip(): pks.append(ln)
        pks_s = [pks[j] for j in rng.permutation(len(pks))]
        shuf_lines.extend(hdr + pks_s + ftr)
    mgf2 = tmp_path / "s2_shuf.mgf"
    mgf2.write_text("\n".join(shuf_lines) + "\n", encoding="utf-8")
    r1 = cupella.search(mgf1, fa, threads=2)
    r2 = cupella.search(mgf2, fa, threads=2)
    assert len(r1.psms) == len(r2.psms)
    if not r1.psms.empty:
        cols = ["sequence", "charge", "is_target", "score", "spectrum_q"]
        a = r1.psms[cols].sort_values(cols).reset_index(drop=True)
        b = r2.psms[cols].sort_values(cols).reset_index(drop=True)
        assert np.array_equal(a["sequence"].to_numpy(), b["sequence"].to_numpy())
        assert np.allclose(a["score"], b["score"], atol=1e-12)
        assert np.allclose(a["spectrum_q"], b["spectrum_q"], atol=1e-12)


def test_tsv_library_column_order_shuffle_invariance(tmp_path: Path) -> None:
    """Reordering TSV spectral-library columns yields bit-identical loaded library."""
    hdr = ["ModifiedPeptide", "PrecursorCharge", "RT", "PrecursorMz", "ProductMz", "LibraryIntensity", "ProteinId", "FragmentType", "FragmentNumber", "FragmentCharge", "Decoy"]
    rows = [
        ["_PEPTIDEK_", "2", "10.5", "464.7", "500.2", "0.5", "P1", "y", "4", "1", "0"],
        ["_PEPTIDEK_", "2", "10.5", "464.7", "600.3", "1.0", "P1", "y", "5", "1", "0"],
        ["_PEPTIDEK_", "2", "10.5", "464.7", "400.1", "0.4", "P1", "y", "3", "1", "0"],
        ["_ALGYVK_", "2", "5.0", "325.2", "400.2", "1.0", "P2", "y", "4", "1", "0"],
        ["_ALGYVK_", "2", "5.0", "325.2", "300.1", "0.8", "P2", "b", "3", "1", "0"],
        ["_ALGYVK_", "2", "5.0", "325.2", "250.0", "0.3", "P2", "b", "2", "1", "0"],
    ]
    p1 = tmp_path / "c1.tsv"
    p1.write_text("\n".join(["\t".join(hdr)] + ["\t".join(r) for r in rows]) + "\n", encoding="utf-8")
    perm = list(np.random.default_rng(73).permutation(len(hdr)))
    p2 = tmp_path / "c2_colshuf.tsv"
    p2.write_text("\n".join(["\t".join(hdr[j] for j in perm)] + ["\t".join(r[j] for j in perm) for r in rows]) + "\n", encoding="utf-8")
    l1 = library.load_tsv_library(p1, 3, 6, 2)
    l2 = library.load_tsv_library(p2, 3, 6, 2)
    assert l1.n_prec == l2.n_prec and l1.pep_seq == l2.pep_seq and l1.mod_seq == l2.mod_seq
    assert np.array_equal(l1.precursor_mz, l2.precursor_mz)
    assert np.array_equal(l1.frag_mz, l2.frag_mz) and np.array_equal(l1.frag_int, l2.frag_int)


def test_tic_preserving_and_rising_depth_null_zero_calls(tmp_path: Path) -> None:
    """TIC-preserving random-m/z null and 1000x rising-TIC ramp null produce 0 calls at 1% & 5% FDR."""
    rng = np.random.default_rng(404)
    aa = list("ACDEFGHKLMNPQRSTVWY")
    fa = tmp_path / "null_prot.fasta"
    fa.write_text("\n".join(f">NP{i}\nM{''.join(rng.choice(aa, 11))}K{''.join(rng.choice(aa, 10))}R" for i in range(40)) + "\n", encoding="utf-8")
    for mode in ("pres", "ramp"):
        outp = tmp_path / f"tic_{mode}.mgf"
        lines = []
        for s in range(250):
            tic = float(rng.lognormal(11.0, 0.8)) * ((1.0 + 999.0 * s / 249.0) if mode == "ramp" else 1.0)
            n_pk = int(rng.integers(25, 120))
            mzs = np.sort(rng.uniform(150.0, 1450.0, size=n_pk))
            w = rng.exponential(1.0, size=n_pk); w /= w.sum()
            ints = tic * w
            pmz = float(rng.uniform(420.0, 980.0))
            lines.extend(["BEGIN IONS", f"TITLE={mode}_{s}", f"SCANS={s+1}", f"RTINSECONDS={10.0 + s * 2.0:.2f}", f"PEPMASS={pmz:.5f}", "CHARGE=2+"])
            for m, iv in zip(mzs, ints):
                lines.append(f"{m:.4f} {iv:.2f}")
            lines.append("END IONS")
        outp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        res = cupella.search(outp, fa, threads=2)
        n1 = int((res.psms["is_target"] & (res.psms["spectrum_q"] <= 0.01)).sum()) if not res.psms.empty else 0
        n5 = int((res.psms["is_target"] & (res.psms["spectrum_q"] <= 0.05)).sum()) if not res.psms.empty else 0
        assert n1 == 0 and n5 == 0, f"{mode} null had false calls: n1={n1}, n5={n5}"
    mgf = tmp_path / "hex.mgf"
    mgf.write_text("BEGIN IONS\nTITLE=h\nPEPMASS=0x1F4\nCHARGE=2+\n200.1 100\nEND IONS\n")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(tmp_path / "o")]) == 2


def test_lib_core_b1_y1_no_target_copy_fallback() -> None:
    """Library precursors containing b1 or y1 transitions must mutate cleanly without copying target sequence."""
    seqs = [
        "WVLGDK", "YASTEK", "FNGQPR", "HVLDMK", "MGLSPK",
        "KASTVR", "RGLDFK", "EVSTLK", "DGLNPR", "QASTYK",
    ]
    n = len(seqs)
    pmz = np.linspace(420.0, 680.0, n, dtype=np.float64)
    z = np.full(n, 2, dtype=np.int32)
    irt = np.linspace(0.1, 0.8, n, dtype=np.float64)
    # 5 fragments each: b1, y1, b2, y3, y4
    nf = 5
    foff = np.arange(0, (n + 1) * nf, nf, dtype=np.int64)
    fmz = np.tile(np.array([205.0, 210.0, 290.0, 410.0, 520.0], dtype=np.float64), n)
    fint = np.tile(np.array([0.8, 0.7, 1.0, 0.9, 0.6], dtype=np.float32), n)
    ftype = np.tile(np.array([0, 1, 0, 1, 1], dtype=np.uint8), n)
    fnum = np.tile(np.array([1, 1, 2, 3, 4], dtype=np.int16), n)
    fz = np.ones(n * nf, dtype=np.uint8)

    # Test with 1 and 4 threads (also verifies 1t == 4t bit-identical parity!)
    out1 = ext.expand_library_with_decoys(seqs, pmz, z, irt, foff, fmz, fint, ftype, fnum, fz, 3, 1)
    out4 = ext.expand_library_with_decoys(seqs, pmz, z, irt, foff, fmz, fint, ftype, fnum, fz, 3, 4)
    assert out1["pep_seq"] == out4["pep_seq"]
    for k in ("prec_mz", "irt", "frag_mz", "frag_offsets"):
        assert np.array_equal(out1[k], out4[k])

    # Every interior precursor (away from exact pmz endpoints) must mutate cleanly away from target sequence
    out_seqs = out1["pep_seq"]
    out_fmz = out1["frag_mz"]
    out_foff = out1["frag_offsets"]
    out_pmz = out1["prec_mz"]
    for i in range(1, n - 1):
        t_seq = out_seqs[i * 4]
        t_fr = out_fmz[out_foff[i * 4] : out_foff[i * 4 + 1]]
        for dr in (1, 2, 3):
            idx = i * 4 + dr
            d_seq = out_seqs[idx]
            assert d_seq != t_seq, f"b1/y1 decoy fell back to target copy for {t_seq} dr={dr}"
            assert d_seq[0] == t_seq[0] and d_seq[-1] == t_seq[-1]
            assert d_seq[2:-2] == t_seq[2:-2]
            assert abs(out_pmz[idx] - out_pmz[i * 4]) > 0.01
            d_fr = out_fmz[out_foff[idx] : out_foff[idx + 1]]
            assert np.all(np.abs(d_fr - t_fr) >= 0.05), "b1/y1 or core fragment left unshifted"


def test_lib_core_probit_irt_and_mz_floor_bounds() -> None:
    """Probit iRT shift stays strictly inside empirical target support and preserves b2>=mz_lo bounds."""
    rng = np.random.default_rng(7)
    aas = list("GASPVTILNDQKEMHFRCYW")
    n = 400
    seqs, pmzs, zs, irts = [], [], [], []
    fmz_l, fint_l, ft_l, fn_l, fz_l = [], [], [], [], []
    foff = [0]
    hydro = {a: (i - 10) / 10.0 for i, a in enumerate("DEKNQRHGSTAPVCMILFYW")}
    for i in range(n):
        L = int(rng.integers(7, 13))
        core = "".join(rng.choice(aas, size=L - 1))
        ct = "K" if (i % 2 == 0) else "R"
        s = core + ct
        seqs.append(s)
        pmzs.append(float(400.0 + 400.0 * rng.random()))
        zs.append(2)
        # Sigmoid-saturated iRT with plateau near 0.88 (like deep-learning predictors)
        raw = sum(hydro[c] for c in s)
        irts.append(float(0.88 / (1.0 + np.exp(-0.5 * raw))))
        fmz_l.extend([220.0 + 80.0 * rng.random(), 350.0, 500.0, 650.0])
        fint_l.extend([0.9, 1.0, 0.8, 0.5])
        ft_l.extend([0, 1, 0, 1])
        fn_l.extend([2, 2, 3, 4])
        fz_l.extend([1, 1, 1, 1])
        foff.append(len(fmz_l))
    irt_a = np.asarray(irts, dtype=np.float64)
    out = ext.expand_library_with_decoys(
        seqs, np.asarray(pmzs, dtype=np.float64), np.asarray(zs, dtype=np.int32), irt_a,
        np.asarray(foff, dtype=np.int64), np.asarray(fmz_l, dtype=np.float64),
        np.asarray(fint_l, dtype=np.float32), np.asarray(ft_l, dtype=np.uint8),
        np.asarray(fn_l, dtype=np.int16), np.asarray(fz_l, dtype=np.uint8), 3, 2,
    )
    d_mask = out["decoy_rank"] > 0
    assert float(out["irt"][d_mask].min()) >= float(irt_a.min()) - 1e-9
    assert float(out["irt"][d_mask].max()) <= float(irt_a.max()) + 1e-9
    # Verify exact mz_lo bound (no 1.0 Da bleed below library floor)
    assert float(out["frag_mz"].min()) >= float(min(fmz_l)) - 1e-3


def test_load_tsv_library_row_shuffle_invariance(tmp_path: Path) -> None:
    """Shuffling input spectral library TSV rows must produce identical decoy arrays."""
    from cupella import library

    header = "ModifiedPeptide\tStrippedPeptide\tPrecursorCharge\tPrecursorMz\tRT\tProteinId\tFragmentType\tFragmentNumber\tFragmentCharge\tFragmentMz\tRelativeIntensity\n"
    rows = []
    for i, seq in enumerate(["ALGYVDSQGK", "FNGQPRSTEK", "WVLGDKASTK", "YASTEKVLDK"]):
        for fn, ft, fmz, fi in [(2, "b", 260.1 + i, 0.9), (3, "y", 340.2 + i, 1.0), (4, "y", 460.3 + i, 0.7), (5, "y", 590.4 + i, 0.5)]:
            rows.append(f"_{seq}_\t{seq}\t2\t{500.0 + 30.0 * i:.4f}\t{0.2 + 0.15 * i:.3f}\tP{i}\t{ft}\t{fn}\t1\t{fmz:.4f}\t{fi:.3f}\n")
    p1 = tmp_path / "lib1.tsv"
    p2 = tmp_path / "lib2.tsv"
    p1.write_text(header + "".join(rows), encoding="utf-8")
    rng = np.random.default_rng(99)
    perm = rng.permutation(len(rows))
    p2.write_text(header + "".join(rows[j] for j in perm), encoding="utf-8")
    l1 = library.load_tsv_library(p1, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=2)
    l2 = library.load_tsv_library(p2, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=2)
    assert l1.pep_seq == l2.pep_seq
    assert np.array_equal(l1.precursor_mz, l2.precursor_mz)
    assert np.array_equal(l1.irt, l2.irt)
    assert np.array_equal(l1.frag_mz, l2.frag_mz)



def test_mz_bin_huge_mz_no_overflow(tmp_path: Path) -> None:
    mgf = tmp_path / "huge.mgf"
    mgf.write_text("BEGIN IONS\nTITLE=h\nSCANS=1\nRTINSECONDS=60.0\nPEPMASS=500.0\nCHARGE=2+\n300.0 100\n300000000.0 50\n500000000000.0 20\nEND IONS\n", encoding="utf-8")
    run = ext.read_mgf(str(mgf))
    idx = ext.build_ms1_index(run, np.array([0], dtype=np.int32))
    assert idx.n_scans == 1


def test_mmap_tsv_non_utf8_no_segfault(tmp_path: Path) -> None:
    """Non-UTF-8 bytes in a TSV spectral library must raise UnicodeDecodeError, never SIGSEGV."""
    hdr = b"ModifiedPeptide\tPrecursorCharge\tRT\tPrecursorMz\tProductMz\tLibraryIntensity\tProteinId\tFragmentType\tFragmentNumber\tFragmentCharge\tDecoy\n"
    for name, bad_row in [
        ("prot_ff", b"_ALGYVK_\t2\t5.0\t325.2\t400.2\t1.0\tP\xff1\ty\t4\t1\t0\n"),
        ("seq_latin1", b"_PEPTID\xe9K_\t2\t5.0\t464.7\t500.2\t1.0\tP1\ty\t4\t1\t0\n"),
    ]:
        p = tmp_path / f"{name}.tsv"
        p.write_bytes(hdr + bad_row * 3)
        assert ext.load_tsv_library_mmap(str(p), 3, 6, 2) is None
        # Fallback path either raises UnicodeDecodeError / pyarrow.ArrowInvalid or replaces invalid bytes cleanly (never SIGSEGV)
        try:
            lib = library.load_tsv_library(p, 3, 6, 2)
            assert isinstance(lib, library.SpectralLibrary)
        except (UnicodeDecodeError, ValueError, RuntimeError):
            pass


def test_score_dia_all_strips_nnls_huge_mz_no_segfault(tmp_path: Path) -> None:
    """NNLS cf_bin with extreme fragment m/z >= 2.15e8 must clamp safely without SIGSEGV."""
    mgf = tmp_path / "huge_dia.mgf"
    lines = []
    for k in range(5):
        lines.extend([
            "BEGIN IONS", f"TITLE=s{k}", f"SCANS={k+1}", f"RTINSECONDS={10.0 + k * 6.0:.1f}",
            "PEPMASS=500.0 1000", "CHARGE=2+",
            "300.0 1000", "400.0 1000", "500.0 1000", "300000000.0 1000", "END IONS",
        ])
    mgf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run = ext.read_mgf(str(mgf))
    scans = np.arange(5, dtype=np.int32)
    par = np.zeros(5, dtype=np.int8)
    ridx = ext.build_dia_run_index(run, np.empty(0, dtype=np.int32), [scans], [par], 1)
    sp_off = np.array([0, 2], dtype=np.int64)
    sp_ids = np.array([0, 1], dtype=np.int32)
    pmz = np.array([500.0, 500.5], dtype=np.float64)
    chg = np.array([2, 2], dtype=np.int32)
    rlo = np.array([0.0, 0.0], dtype=np.float32)
    rhi = np.array([2.0, 2.0], dtype=np.float32)
    foff = np.array([0, 4, 8], dtype=np.int64)
    fmz = np.array([300.0, 400.0, 500.0, 3.0e8, 300.0, 400.0, 500.0, 3.0e8], dtype=np.float64)
    fint = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    pid = np.array([0, 1], dtype=np.int32)
    seq_b = b"ALGYVDSQGKVLSPADKTNVK"
    seq_off = np.array([0, 10, 21], dtype=np.int64)
    use_x = np.array([0, 0], dtype=np.uint8)
    e32 = np.empty(0, dtype=np.float32)
    h = ext.score_dia_all_strips_packed(
        ridx, sp_off, sp_ids, pmz, chg, rlo, rhi, foff, fmz, fint,
        20.0, 0.0, 15.0, 0.0, 1.5, 2, 1, 0.0,
        pid, seq_b, seq_off, use_x, True,
        e32, 0.0, 1, 5.0, 5.0,
    )
    assert "prec_idx" in h


def test_wide_input_dia_window_and_dense_spectrum_zero_fp(tmp_path: Path) -> None:
    """Wide 800-Da single DIA window with 2,000-peak dense random spectra finishes cleanly with 0 FPs."""
    rng = np.random.default_rng(909)
    spectra = []
    for cyc in range(15):
        rt = cyc * 0.1
        m1 = np.sort(rng.uniform(350.0, 1250.0, 200))
        i1 = rng.exponential(500.0, 200)
        spectra.append((cyc * 2 + 1, 1, rt, 0.0, 0.0, m1, i1))
        m2 = np.sort(rng.uniform(150.0, 1800.0, 2000))
        i2 = rng.exponential(500.0, 2000)
        spectra.append((cyc * 2 + 2, 2, rt + 0.01, 400.0, 1200.0, m2, i2))
    mzml = tmp_path / "wide_dense.mzML"
    _write_synthetic_dia_mzml(mzml, spectra)
    fa = tmp_path / "w.fasta"
    fa.write_text(">W1\nMALGYVDSQGKR\n>W2\nVLSPADKTNVK\n", encoding="utf-8")
    res = cupella.search(mzml, fa, threads=2)
    n1 = int((res.psms["is_target"] & (res.psms["precursor_q"] <= 0.01)).sum()) if not res.psms.empty else 0
    assert n1 == 0

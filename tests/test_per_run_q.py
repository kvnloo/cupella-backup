"""Tests for per-run DIA run_precursor_q, protein_matrix gating, invariances, and R=2 structureless null."""

from __future__ import annotations

import base64
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import cupella
from cupella import engine, library

_AA_MASS = {
    "A": 71.0371138, "C": 160.0306485, "D": 115.0269430, "E": 129.0425931,
    "F": 147.0684139, "G": 57.0214637, "H": 137.0589119, "I": 113.0840640,
    "K": 128.0949630, "L": 113.0840640, "M": 131.0404846, "N": 114.0429274,
    "P": 97.0527638, "Q": 128.0585775, "R": 156.1011110, "S": 87.0320284,
    "T": 101.0476785, "V": 99.0684139, "W": 186.0793129, "Y": 163.0633285,
}
_H2O = 18.0105647
_PROTON = 1.007276466621


def _mono_pmz_and_by(seq: str, z: int = 2) -> tuple[float, list[float], list[float]]:
    masses = [_AA_MASS[c] for c in seq]
    neutral = sum(masses) + _H2O
    pmz = (neutral + z * _PROTON) / float(z)
    b_ions: list[float] = []
    acc = 0.0
    for m in masses[:-1]:
        acc += m
        b_ions.append(acc + _PROTON)
    y_ions: list[float] = []
    acc = _H2O
    for m in reversed(masses[1:]):
        acc += m
        y_ions.append(acc + _PROTON)
    return pmz, b_ions, y_ions


def _write_synthetic_dia_mzml(
    path: Path,
    spectra: list[tuple[int, int, float, float, float, np.ndarray, np.ndarray]],
) -> None:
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
        lines.append(
            f'        <scanList count="1"><scan>'
            f'<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt_min:.5f}" unitAccession="UO:0000031"/>'
            f'</scan></scanList>'
        )
        if ms_level == 2:
            mid = 0.5 * (iso_lo + iso_hi)
            half = 0.5 * (iso_hi - iso_lo)
            lines.append('        <precursorList count="1"><precursor><isolationWindow>')
            lines.append(f'          <cvParam cvRef="MS" accession="MS:1000827" value="{mid:.4f}"/>')
            lines.append(f'          <cvParam cvRef="MS" accession="MS:1000828" value="{half:.4f}"/>')
            lines.append(f'          <cvParam cvRef="MS" accession="MS:1000829" value="{half:.4f}"/>')
            lines.append('        </isolationWindow></precursor></precursorList>')
        lines.append('        <binaryDataArrayList count="2">')
        lines.append(
            '          <binaryDataArray><cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/><cvParam accession="MS:1000514"/>'
            f'<binary>{_enc(mz64)}</binary></binaryDataArray>'
        )
        lines.append(
            '          <binaryDataArray><cvParam accession="MS:1000521"/><cvParam accession="MS:1000574"/><cvParam accession="MS:1000515"/>'
            f'<binary>{_enc(in32)}</binary></binaryDataArray>'
        )
        lines.append('        </binaryDataArrayList>')
        lines.append('      </spectrum>')
    lines.extend(['    </spectrumList>', '  </run>', '</mzML>'])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_synthetic_library(tmp_path: Path, n_prots: int = 40, peps_per_prot: int = 4, seed: int = 101) -> tuple[Path, list[tuple[str, str, float, list[float], list[float], float]]]:
    """Create a deterministic tryptic spectral library TSV with realistic b/y fragment ions."""
    rng = np.random.default_rng(seed)
    aa_pool = list("ADEFGHKLNPQRSTVY")
    rows = [
        "ModifiedPeptideSequence\tPrecursorCharge\tPrecursorMz\tNormalizedRetentionTime\tProteinId\tProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge"
    ]
    planted_meta: list[tuple[str, str, float, list[float], list[float], float]] = []
    seen_il: set[str] = set()
    p_counter = 0
    for pi in range(n_prots):
        prot_id = f"PROT_{pi:03d}"
        made = 0
        while made < peps_per_prot:
            length = int(rng.integers(8, 13))
            core = "".join(rng.choice(aa_pool, size=length - 1))
            seq = core + ("K" if (p_counter % 2 == 0) else "R")
            il = seq.replace("I", "L")
            if il in seen_il:
                continue
            seen_il.add(il)
            p_counter += 1
            made += 1
            z = 2
            pmz, b_ions, y_ions = _mono_pmz_and_by(seq, z)
            if not (420.0 <= pmz <= 880.0):
                continue
            irt = float(5.0 + 45.0 * (p_counter / float(n_prots * peps_per_prot + 1)))
            fmzs, fints, ftypes, fnums = [], [], [], []
            cands = []
            for k_i, mz_v in enumerate(y_ions, start=1):
                if k_i >= 2 and 200.0 <= mz_v <= 1400.0:
                    cands.append((float(mz_v), "y", k_i))
            for k_i, mz_v in enumerate(b_ions, start=1):
                if k_i >= 2 and 200.0 <= mz_v <= 1400.0:
                    cands.append((float(mz_v), "b", k_i))
            if len(cands) < 6:
                continue
            cands = cands[:8]
            wts = np.linspace(1.0, 0.25, len(cands))
            for (mz_v, ft, fn), wt in zip(cands, wts):
                fmzs.append(mz_v)
                fints.append(float(wt))
                ftypes.append(ft)
                fnums.append(fn)
                rows.append(f"{seq}\t{z}\t{pmz:.5f}\t{irt:.3f}\t{prot_id}\t{mz_v:.5f}\t{wt:.4f}\t{ft}\t{fn}\t1")
            planted_meta.append((seq, prot_id, pmz, fmzs, fints, irt))
    tsv_path = tmp_path / "syn_lib.tsv"
    tsv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return tsv_path, planted_meta


def _render_dia_run(
    path: Path,
    planted: list[tuple[str, str, float, list[float], list[float], float]],
    *,
    seed: int,
    rt_shift: float = 0.0,
    scale: float = 1.0,
    n_cycles: int = 90,
    rt_max: float = 55.0,
    n_bg_peaks: int = 35,
) -> None:
    """Render a synthetic 2-window DIA mzML with Gaussian XICs for `planted` plus uniform background."""
    rng = np.random.default_rng(seed)
    windows = [(400.0, 650.0), (650.0, 900.0)]
    rts = np.linspace(1.0, rt_max, n_cycles)
    sigma_rt = 0.35
    spectra: list[tuple[int, int, float, float, float, np.ndarray, np.ndarray]] = []
    scan = 1
    for rt in rts:
        # MS1 scan
        m1_mz = list(rng.uniform(400.0, 900.0, size=n_bg_peaks))
        m1_in = list(rng.exponential(200.0, size=n_bg_peaks))
        for _, _, pmz, _, _, irt in planted:
            dt = float(rt) - (irt + rt_shift)
            if abs(dt) <= 3.5 * sigma_rt:
                g = float(np.exp(-0.5 * (dt / sigma_rt) ** 2))
                for iso_k, rel in ((0, 1.0), (1, 0.55), (2, 0.18)):
                    m1_mz.append(pmz + iso_k * 1.003355 / 2.0)
                    m1_in.append(scale * 50000.0 * rel * g)
        m1_mz_a = np.asarray(m1_mz, dtype=np.float64)
        m1_in_a = np.asarray(m1_in, dtype=np.float32)
        ord1 = np.argsort(m1_mz_a)
        spectra.append((scan, 1, float(rt), 0.0, 0.0, m1_mz_a[ord1], m1_in_a[ord1]))
        scan += 1
        # MS2 windows
        for w_lo, w_hi in windows:
            m2_mz = list(rng.uniform(200.0, 1400.0, size=n_bg_peaks))
            m2_in = list(rng.exponential(150.0, size=n_bg_peaks))
            for _, _, pmz, fmzs, fints, irt in planted:
                if not (w_lo <= pmz < w_hi):
                    continue
                dt = float(rt) - (irt + rt_shift)
                if abs(dt) <= 3.5 * sigma_rt:
                    g = float(np.exp(-0.5 * (dt / sigma_rt) ** 2))
                    for fmz, fi in zip(fmzs, fints):
                        m2_mz.append(fmz)
                        m2_in.append(scale * 30000.0 * fi * g)
            m2_mz_a = np.asarray(m2_mz, dtype=np.float64)
            m2_in_a = np.asarray(m2_in, dtype=np.float32)
            ord2 = np.argsort(m2_mz_a)
            spectra.append((scan, 2, float(rt), w_lo, w_hi, m2_mz_a[ord2], m2_in_a[ord2]))
            scan += 1
    _write_synthetic_dia_mzml(path, spectra)


def test_empty_dia_schema_has_run_precursor_q() -> None:
    ed = engine._empty_result("dia", [{"run_id": "r1", "file": "r1.mzML", "mode": "dia", "n_spectra": 0}], {})
    assert "precursor_q" in ed.psms.columns
    assert "run_precursor_q" in ed.psms.columns
    assert "spectrum_q" in ed.psms.columns
    ea = engine._empty_result("dda", [], {})
    assert "run_precursor_q" not in ea.psms.columns


def test_quantify_dia_proteins_gates_run_precursor_q() -> None:
    # Run r1 has run_precursor_q = 0.85 (> 0.01) for P1: (P1, r1) stays NaN in protein_matrix and 0 in precursor_counts.
    df = pd.DataFrame({
        "is_target": [True, True, True, True],
        "precursor_q": [0.001, 0.001, 0.001, 0.001],
        "run_precursor_q": [0.001, 0.85, 0.001, 0.001],
        "protein_q": [0.001, 0.001, 0.001, 0.001],
        "prec_idx": [0, 0, 1, 1],
        "run_idx": [0, 1, 0, 1],
        "run_id": ["r0", "r1", "r0", "r1"],
        "protein_group": ["P1", "P1", "P2", "P2"],
        **{f"fa_{i}": [100.0, 50.0, 100.0, 100.0] for i in range(12)},
    })
    pm, cm, _ = engine._quantify_dia_proteins(df, ["r0", "r1"], 0.01)
    assert np.isfinite(pm.loc["P1", "r0"]) and int(cm.loc["P1", "r0"]) == 1
    assert np.isnan(pm.loc["P1", "r1"]) and int(cm.loc["P1", "r1"]) == 0
    assert np.isfinite(pm.loc["P2", "r0"]) and np.isfinite(pm.loc["P2", "r1"])


def test_single_run_dia_run_precursor_q_equals_precursor_q(tmp_path: Path) -> None:
    # Plant >= 45 proteins (needed so Multi-Knockoff+ m=3 reaches protein_q <= 0.01: 1/(3*45) < 0.01)
    tsv_p, meta = _build_synthetic_library(tmp_path, n_prots=80, peps_per_prot=3, seed=201)
    run_a = tmp_path / "run_single.mzML"
    _render_dia_run(run_a, meta[:150], seed=202)
    res = cupella.search(run_a, library=tsv_p, threads=2)
    assert "run_precursor_q" in res.psms.columns
    assert np.array_equal(
        res.psms["run_precursor_q"].to_numpy(dtype=np.float64),
        res.psms["precursor_q"].to_numpy(dtype=np.float64),
    )
    n_t1 = int((res.psms["is_target"] & (res.psms["run_precursor_q"] <= 0.01)).sum())
    assert n_t1 >= 60
    assert int(res.protein_matrix["run_single"].notna().sum()) >= 35


def test_two_run_dia_sample_b_absent_zero_matrix_leak(tmp_path: Path) -> None:
    # Run A carries 150 planted peptides (~50 proteins); Run B is pure random background (0 planted peptides).
    # Searched jointly (R=2), Run B must receive 0 run_precursor_q <= 0.01 calls and 0 populated matrix cells.
    tsv_p, meta = _build_synthetic_library(tmp_path, n_prots=80, peps_per_prot=3, seed=301)
    run_a = tmp_path / "sample_A_present.mzML"
    run_b = tmp_path / "sample_B_absent.mzML"
    _render_dia_run(run_a, meta[:150], seed=302)
    _render_dia_run(run_b, [], seed=303)
    res = cupella.search([run_a, run_b], library=tsv_p, threads=2)
    df = res.psms
    assert "run_precursor_q" in df.columns
    ra = df[df["is_target"] & (df["run_id"] == "sample_A_present")]
    rb = df[df["is_target"] & (df["run_id"] == "sample_B_absent")]
    assert int((ra["run_precursor_q"] <= 0.01).sum()) >= 60
    assert int((rb["run_precursor_q"] <= 0.01).sum()) == 0
    assert int(res.protein_matrix["sample_A_present"].notna().sum()) >= 35
    assert int(res.protein_matrix["sample_B_absent"].notna().sum()) == 0
    assert int((res.precursor_counts["sample_B_absent"] > 0).sum()) == 0


def test_clause5_structureless_r2_dia_null_zero_calls(tmp_path: Path) -> None:
    # Clause-(5) R=2 structureless uniform-random DIA null at 3 sizes (constant peak density)
    # through the full multi-run DIA path -> 0 calls at 1% & 5% FDR across every size.
    tsv_p, _ = _build_synthetic_library(tmp_path, n_prots=60, peps_per_prot=4, seed=401)
    lib_obj = library.load_tsv_library(tsv_p, n_decoys_per_target=3, max_frags_per_prec=8, n_threads=1)
    for idx_s, n_cyc in enumerate((30, 60, 120)):
        null_1 = tmp_path / f"null_uniform_{n_cyc}_1.mzML"
        null_2 = tmp_path / f"null_uniform_{n_cyc}_2.mzML"
        _render_dia_run(null_1, [], seed=402 + 2 * idx_s, n_cycles=n_cyc, rt_max=float(n_cyc) * 0.6, n_bg_peaks=40)
        _render_dia_run(null_2, [], seed=403 + 2 * idx_s, n_cycles=n_cyc, rt_max=float(n_cyc) * 0.6, n_bg_peaks=40)
        res = cupella.search([null_1, null_2], library=lib_obj, threads=2)
        assert "run_precursor_q" in res.psms.columns
        assert res.diagnostics["nan_count"] == 0 and res.diagnostics["inf_count"] == 0
        if not res.psms.empty:
            t_df = res.psms[res.psms["is_target"]]
            assert int((t_df["precursor_q"] <= 0.01).sum()) == 0
            assert int((t_df["precursor_q"] <= 0.05).sum()) == 0
            assert int((t_df["run_precursor_q"] <= 0.01).sum()) == 0
            assert int((t_df["run_precursor_q"] <= 0.05).sum()) == 0
        if not res.proteins.empty:
            tp = res.proteins[res.proteins["is_target"]]
            assert int((tp["protein_q"] <= 0.01).sum()) == 0
            assert int((tp["protein_q"] <= 0.05).sum()) == 0
        assert int(res.protein_matrix.notna().sum().sum()) == 0


def test_r2_dia_rename_reverse_and_thread_invariance(tmp_path: Path) -> None:
    # Shared + run-specific planted peptides across 2 runs with distinct RT shift & scale;
    # verify exact bit-for-bit parity under filename rename + reverse CLI order AND 1t == 4t.
    tsv_p, meta = _build_synthetic_library(tmp_path, n_prots=90, peps_per_prot=3, seed=501)
    raw_1 = tmp_path / "raw_1.mzML"
    raw_2 = tmp_path / "raw_2.mzML"
    _render_dia_run(raw_1, meta[:150], seed=502, rt_shift=0.0, scale=1.0)
    _render_dia_run(raw_2, meta[:120] + meta[150:180], seed=503, rt_shift=0.4, scale=2.0)

    a1 = tmp_path / "aaa_first.mzML"
    b1 = tmp_path / "zzz_second.mzML"
    a2 = tmp_path / "zzz_first.mzML"
    b2 = tmp_path / "aaa_second.mzML"
    os.symlink(raw_1, a1)
    os.symlink(raw_2, b1)
    os.symlink(raw_1, a2)
    os.symlink(raw_2, b2)

    lib_obj = library.load_tsv_library(tsv_p, n_decoys_per_target=3, max_frags_per_prec=8, n_threads=1)
    r_fwd_1t = cupella.search([a1, b1], library=lib_obj, threads=1)
    r_rev_1t = cupella.search([b2, a2], library=lib_obj, threads=1)
    r_fwd_4t = cupella.search([a1, b1], library=lib_obj, threads=4)

    for col in ("run_precursor_q", "precursor_q", "score"):
        v_fwd = r_fwd_1t.psms.sort_values(["run_idx", "prec_idx"])[col].to_numpy(dtype=np.float64)
        v_rev = r_rev_1t.psms.sort_values(["run_idx", "prec_idx"])[col].to_numpy(dtype=np.float64)
        v_4t = r_fwd_4t.psms.sort_values(["run_idx", "prec_idx"])[col].to_numpy(dtype=np.float64)
        assert float(np.max(np.abs(v_fwd - v_rev))) == 0.0, f"rename/reverse diff on {col}"
        assert float(np.max(np.abs(v_fwd - v_4t))) == 0.0, f"1t vs 4t diff on {col}"

    # Check protein_matrix exact equality (aligned by physical run identity)
    pm1 = r_fwd_1t.protein_matrix.rename(columns={"aaa_first": "R1", "zzz_second": "R2"}).sort_index()
    pm2 = r_rev_1t.protein_matrix.rename(columns={"zzz_first": "R1", "aaa_second": "R2"}).sort_index()
    pm4 = r_fwd_4t.protein_matrix.rename(columns={"aaa_first": "R1", "zzz_second": "R2"}).sort_index()
    assert list(pm1.index) == list(pm2.index) == list(pm4.index)
    assert len(pm1.index) >= 35
    for col in ("R1", "R2"):
        a = pm1[col].to_numpy(dtype=np.float64)
        b = pm2[col].to_numpy(dtype=np.float64)
        c = pm4[col].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b))
        assert np.array_equal(np.isnan(a), np.isnan(c))
        fin = np.isfinite(a)
        assert int(fin.sum()) >= 30
        assert float(np.max(np.abs(a[fin] - b[fin]))) == 0.0
        assert float(np.max(np.abs(a[fin] - c[fin]))) == 0.0



def test_quantify_dia_proteins_gates_run_protein_q_against_donor_leak() -> None:
    """When a protein has cohort protein_q <= 0.01 (donated by r0) and a single precursor with run_precursor_q <= 0.01
    in r1, run_protein_q > 0.01 in r1 must keep (P1, r1) NaN in protein_matrix (strict donor-conditioned MBR control)."""
    df = pd.DataFrame({
        "is_target": [True, True, True, True],
        "precursor_q": [0.001, 0.001, 0.001, 0.001],
        "run_precursor_q": [0.001, 0.008, 0.001, 0.001],
        "protein_q": [0.0005, 0.0005, 0.0005, 0.0005],
        "run_protein_q": [0.0005, 0.12, 0.0005, 0.0005],
        "prec_idx": [0, 0, 1, 1],
        "run_idx": [0, 1, 0, 1],
        "run_id": ["r0", "r1", "r0", "r1"],
        "protein_group": ["P1", "P1", "P2", "P2"],
        **{f"fa_{i}": [100.0, 50.0, 100.0, 100.0] for i in range(12)},
    })
    pm, cm, _ = engine._quantify_dia_proteins(df, ["r0", "r1"], 0.01)
    assert np.isfinite(pm.loc["P1", "r0"]) and int(cm.loc["P1", "r0"]) == 1
    assert np.isnan(pm.loc["P1", "r1"]) and int(cm.loc["P1", "r1"]) == 0
    assert np.isfinite(pm.loc["P2", "r0"]) and np.isfinite(pm.loc["P2", "r1"])



def test_attested_q_of_blocks_homologous_shared_peptide_false_transfer() -> None:
    """When a shared conserved peptide (e.g. Actin) is razor-assigned to ACT1_YEAST in the cohort (because
    donor runs have abundant unique Yeast peptides), a pure Human run that explains that shared peptide
    parsimoniously via ACTB_HUMAN alone must assign run_protein_q == 1.0 (not 0.001) to the ACT1_YEAST row."""
    from cupella.fdr import infer_protein_groups
    # 3 peptides: pep 0 unique to HUMAN (prot 0), pep 1 shared HUMAN+YEAST (prots 0,1), pep 2 & 3 unique to YEAST (prot 1)
    # plus 20 background target/decoy proteins so q-values can reach <= 0.01
    pnames = ["ACTB_HUMAN", "ACT1_YEAST"] + [f"BG_{i}" for i in range(60)]
    offsets = [0, 1, 3, 4, 5]
    pids = [0, 0, 1, 1]
    for i in range(60):
        pids.append(2 + i)
        offsets.append(len(pids))
    pep_off = np.array(offsets, dtype=np.int64)
    pep_ids = np.array(pids, dtype=np.int32)

    # Cohort: ACT1_YEAST has 2 strong unique peptides (peps 2,3) + shared pep 1; ACTB_HUMAN has 1 unique peptide (pep 0)
    coh_peps = np.array([0, 1, 2, 3] + [4 + i for i in range(60)], dtype=np.int32)
    coh_sc = np.array([12.0, 11.0, 15.0, 14.0] + [10.0] * 55 + [1.0] * 5, dtype=np.float64)
    coh_dr = np.array([0, 0, 0, 0] + [0] * 55 + [1] * 5, dtype=np.int32)
    g_coh = infer_protein_groups(coh_sc, coh_dr, coh_peps, pep_off, pep_ids, pnames, 3, 1)
    # Cohort razor assigns shared pep 1 to ACT1_YEAST (2 unique + 1 shared = 3 peptides > ACTB_HUMAN's 1 unique + 1 shared = 2)
    assert g_coh.name_of(np.array([1]), np.array([0]), [""])[0] == "ACT1_YEAST"

    # Run 1 (pure Human): peps 2 & 3 (unique Yeast) are ABSENT! Only pep 0 (unique Human), pep 1 (shared), and BG observed
    r1_peps = np.array([0, 1] + [4 + i for i in range(60)], dtype=np.int32)
    r1_sc = np.array([12.0, 11.0] + [10.0] * 55 + [1.0] * 5, dtype=np.float64)
    r1_dr = np.array([0, 0] + [0] * 55 + [1] * 5, dtype=np.int32)
    g_r1 = infer_protein_groups(r1_sc, r1_dr, r1_peps, pep_off, pep_ids, pnames, 3, 1)
    # In Run 1, parsimony subsumes ACT1_YEAST completely into ACTB_HUMAN!
    assert g_r1.name_of(np.array([1]), np.array([0]), [""])[0] == "ACTB_HUMAN"
    # Raw q_of(pep 1) would leak ACTB_HUMAN's confident q-value onto cohort group ACT1_YEAST; attested_q_of returns 1.0!
    q_raw = g_r1.q_of(np.array([0, 1]), np.array([0, 0]))
    q_att = g_r1.attested_q_of(np.array([0, 1]), np.array([0, 0]), g_coh)
    assert q_raw[0] < 0.05 and q_raw[1] < 0.05
    assert q_att[0] == q_raw[0]
    assert q_att[1] == 1.0

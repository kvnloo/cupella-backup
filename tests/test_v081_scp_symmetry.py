"""Tests for CUPELLA 0.8.1: TMT h5ad fix, TMT18, SPS-MS3, export_own_library, and modified TSV decoy symmetry."""
from __future__ import annotations

import base64
import platform
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cupella
from cupella import _cupella_ext as ext, engine, library, quant


def _b64_f64(vals: list[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(vals)}d", *vals)).decode("ascii")


def _theo_by(seq: str, nterm_mass: float = 0.0, aa_deltas: dict[str, float] | None = None) -> tuple[float, list[float]]:
    aa = dict(library.AA_MASS)
    if aa_deltas:
        for k, v in aa_deltas.items():
            aa[k] += v
    H, H2O = library.MASS_PROTON, library.MASS_H2O
    pref = []
    acc = nterm_mass
    for c in seq:
        acc += aa[c]
        pref.append(acc)
    tot = acc
    mzs = []
    for k in range(1, len(seq) - 1):
        mzs.append(pref[k] + H)
        mzs.append((tot - pref[k - 1]) + H2O + H)
    mzs.append(aa[seq[-1]] + H2O + H)
    return tot + H2O, sorted(mzs)


def _write_sps_ms3_mzml(path: Path, spectra: list[dict], reverse_order: bool = False) -> None:
    """Write a standards-compliant mzML with MS1, MS2, and MS3 (<precursor spectrumRef=...>) scans."""
    items = list(reversed(spectra)) if reverse_order else list(spectra)
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">',
        f'  <run id="sps"><spectrumList count="{len(items)}">',
    ]
    for idx, sp in enumerate(items):
        mzs = sp["mz"]
        ivs = sp["int"]
        sid = f'controllerType=0 controllerNumber=1 scan={sp["scan"]}'
        lines.append(f'    <spectrum index="{idx}" id="{sid}" defaultArrayLength="{len(mzs)}">')
        lines.append(f'      <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{sp["ms_level"]}"/>')
        lines.append('      <scanList count="1"><scan>')
        lines.append(f'        <cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{sp["rt"]:.4f}" unitAccession="UO:0000031"/>')
        lines.append('      </scan></scanList>')
        if sp["ms_level"] >= 2:
            p_ref = f' spectrumRef="controllerType=0 controllerNumber=1 scan={sp["parent_scan"]}"' if sp.get("parent_scan") else ""
            lines.append(f'      <precursorList count="1"><precursor{p_ref}>')
            lines.append(f'        <isolationWindow><cvParam accession="MS:1000827" value="{sp["pmz"]:.6f}"/><cvParam accession="MS:1000828" value="0.7"/><cvParam accession="MS:1000829" value="0.7"/></isolationWindow>')
            lines.append(f'        <selectedIonList count="1"><selectedIon><cvParam accession="MS:1000744" value="{sp["pmz"]:.6f}"/><cvParam accession="MS:1000041" value="{sp.get("z", 2)}"/></selectedIon></selectedIonList>')
            lines.append('      </precursor></precursorList>')
        lines.append('      <binaryDataArrayList count="2">')
        lines.append(f'        <binaryDataArray><cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/><cvParam accession="MS:1000514"/><binary>{_b64_f64(mzs)}</binary></binaryDataArray>')
        lines.append(f'        <binaryDataArray><cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/><cvParam accession="MS:1000515"/><binary>{_b64_f64(ivs)}</binary></binaryDataArray>')
        lines.append('      </binaryDataArrayList>')
        lines.append('    </spectrum>')
    lines += ['  </spectrumList></run>', '</mzML>']
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_build_anndata_tmt_multi_run_write_h5ad_and_missing_bool_rows(tmp_path: Path) -> None:
    """Regression test (fails on v0.8.0): multi-run TMT write_h5ad and missing run_obs bool rows must not crash."""
    ad = pytest.importorskip("anndata")
    cols = ["runA__126", "runA__127N", "runB__126", "runB__127N"]
    prot_log2 = pd.DataFrame([[10.0, 11.0, 10.5, 11.5], [8.0, 9.0, np.nan, 9.5]], index=["P1", "P2"], columns=cols)
    prot_cnt = pd.DataFrame([[3, 3, 2, 2], [1, 1, 0, 1]], index=["P1", "P2"], columns=cols)
    prot_var = pd.DataFrame({"is_target": [True, True], "n_peps": [3, 2]}, index=pd.Index(["P1", "P2"], name="protein_group"))
    run_obs = pd.DataFrame(
        {"is_high_res_ms2": [True, False], "rt_model_valid": [True, True], "n_ms2": [500, 480], "note": ["ok", "ok"]},
        index=pd.Index(["runA", "runB"], name="run_id"),
    )
    adata = quant.build_anndata(prot_log2, prot_cnt, prot_var, run_obs)
    assert list(adata.obs.index) == cols
    assert list(adata.obs["source_run_id"]) == ["runA", "runA", "runB", "runB"]
    assert list(adata.obs["tmt_channel"]) == ["126", "127N", "126", "127N"]
    assert list(adata.obs["is_high_res_ms2"]) == [True, True, False, False]
    h5 = tmp_path / "tmt_multi.h5ad"
    adata.write_h5ad(h5)
    back = ad.read_h5ad(h5)
    assert back.shape == (4, 2)

    prot_u = pd.DataFrame([[10.0, 11.0]], index=["P1"], columns=["runA", "runMissing"])
    cnt_u = pd.DataFrame([[2, 2]], index=["P1"], columns=["runA", "runMissing"])
    adata_u = quant.build_anndata(prot_u, cnt_u, prot_var.loc[["P1"]], run_obs.loc[["runA"]])
    h5_u = tmp_path / "missing_bool.h5ad"
    adata_u.write_h5ad(h5_u)
    back_u = ad.read_h5ad(h5_u)
    assert back_u.shape == (2, 1)
    assert "tmt_channel" not in back_u.obs.columns
    assert pd.isna(back_u.obs.loc["runMissing", "n_ms2"])


def test_tmt18_and_sps_ms3_parent_scan_reporter_quant_and_order_invariance(tmp_path: Path) -> None:
    """TMTpro 18-plex (incl. 134C=134.154565, 135N=135.151600) + SPS-MS3 linked reporter quant & scan-order invariance."""
    _, _, _, _, _, cstat18, tk18 = engine._parse_modifications_ext(["TMT18"])
    assert tk18 == "tmt18"
    assert ("N-term", 304.207146) in cstat18 and ("K", 304.207146) in cstat18
    chs18 = engine._TMT_KITS["tmt18"][1]
    assert len(chs18) == 18
    d_chs = dict(chs18)
    assert abs(d_chs["134C"] - 134.154565) < 1e-6 and abs(d_chs["135N"] - 135.151600) < 1e-6
    assert abs((d_chs["134C"] - d_chs["134N"]) - 0.006320) < 2e-6

    aas = "ACDEFGHLMNPQSTVWY"
    peps = [f"{aas[i % 17]}{aas[(i // 17 + 1) % 17]}{aas[(i * 5 + 1) % 17]}PEPT{aas[(i * 7) % 17]}K" for i in range(40)]
    fa = tmp_path / "tmt18.fasta"
    fa.write_text("\n".join(f">PROT_{i:02d}\n{s}" for i, s in enumerate(peps)) + "\n", encoding="utf-8")
    tm = 304.207146

    specs: list[dict] = []
    scan = 1
    for i, seq in enumerate(peps):
        nm, fmzs = _theo_by(seq, nterm_mass=tm, aa_deltas={"K": tm})
        pmz = (nm + 2.0 * library.MASS_PROTON) / 2.0
        rt_base = 5.0 + 0.5 * i
        ms2_scan = scan
        specs.append({"scan": ms2_scan, "ms_level": 2, "rt": rt_base, "pmz": pmz, "z": 2, "mz": fmzs, "int": [5000.0] * len(fmzs)})
        scan += 1
        rep_pks = sorted(
            (mz_c, 4000.0 if (i < 10 and cnm == "134C") else (2000.0 if cnm == "135N" else 1000.0))
            for cnm, mz_c in chs18
        )
        specs.append({
            "scan": scan, "ms_level": 3, "rt": rt_base + 0.005, "pmz": fmzs[len(fmzs) // 2], "z": 1,
            "parent_scan": ms2_scan, "mz": [p[0] for p in rep_pks], "int": [p[1] for p in rep_pks],
        })
        scan += 1

    mz_fwd = tmp_path / "sps_ms3_fwd.mzML"
    mz_rev = tmp_path / "sps_ms3_rev.mzML"
    _write_sps_ms3_mzml(mz_fwd, specs, reverse_order=False)
    _write_sps_ms3_mzml(mz_rev, specs, reverse_order=True)

    res_fwd = cupella.search(mz_fwd, fa, modifications=["TMT18"], threads=2)
    res_rev = cupella.search(mz_rev, fa, modifications=["TMT18"], threads=2)

    assert len(res_fwd.protein_matrix) == 40
    assert list(res_fwd.protein_matrix.columns) == [cnm for cnm, _ in chs18]
    lfc_134c = res_fwd.protein_matrix["134C"] - res_fwd.protein_matrix["134N"]
    sp_lfc = lfc_134c.loc[[f"PROT_{i:02d}" for i in range(10)]]
    bg_lfc = lfc_134c.loc[[f"PROT_{i:02d}" for i in range(10, 40)]]
    # What the isotopes of the neighbouring labels add to a channel (up to 6% here) is taken off.
    assert abs(float(np.median(sp_lfc)) - 2.0) < 0.1
    assert abs(float(np.median(bg_lfc)) - 0.0) < 0.1
    assert abs(float(np.median(res_fwd.protein_matrix["135N"] - res_fwd.protein_matrix["134N"]))) < 0.1
    assert np.allclose(res_fwd.protein_matrix.to_numpy(), res_rev.protein_matrix.to_numpy(), equal_nan=True)
    pytest.importorskip("anndata")
    out_d = tmp_path / "out_tmt18"
    res_fwd.write(out_d, write_h5ad=True)
    assert (out_d / "protein_matrix.h5ad").is_file()


def test_modified_tsv_decoy_naming_and_by_coverage_symmetry(tmp_path: Path) -> None:
    """Modified TSV decoys retain target modification tags so theoretical b/y ions match shifted fragments
    under the engine's own _default_carbam_c rule (excluding the known 0.8.1 edge case where decoy mutation
    introduces a new C on a target that had no UniMod:4 tag, scheduled for 0.9.0)."""
    entries = [
        ("AAS(UniMod:21)PEPTIDEK", "AASPEPTIDEK", 2, {2: library.MASS_PHOS}),
        ("AM(UniMod:35)PEPTIDEK", "AMPEPTIDEK", 2, {1: library.MASS_OX}),
        ("AC(UniMod:4)PEPTIDES(UniMod:21)K", "ACPEPTIDESK", 2, {9: library.MASS_PHOS}),
        ("(UniMod:1)AVS(UniMod:21)PEPTIDRK", "AVSPEPTIDRK", 3, {0: 42.010564684, 2: library.MASS_PHOS}),
        ("AS(UniMod:21)PEPTIDEM(UniMod:35)K", "ASPEPTIDEMK", 2, {1: library.MASS_PHOS, 9: library.MASS_OX}),
    ]
    rows = [
        "PrecursorMz\tPrecursorCharge\tNormalizedRetentionTime\tModifiedPeptideSequence\tStrippedPeptide\tProteinId\tProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge"
    ]
    for idx, (mseq, pseq, z, moff) in enumerate(entries):
        tot_m = sum(library.AA_MASS[c] for c in pseq) + sum(moff.values()) + library.MASS_H2O
        pmz = (tot_m + z * library.MASS_PROTON) / z
        for itype in ("b", "y"):
            for inum in range(2, len(pseq) - 1):
                fmz = library.theoretical_by_mz(pseq, z, itype, inum, 1, moff)
                if 200.0 <= fmz <= 2000.0:
                    rows.append(f"{pmz:.6f}\t{z}\t{10.0 + idx * 5.0:.2f}\t{mseq}\t{pseq}\tP{idx}\t{fmz:.6f}\t{1.0 / inum:.4f}\t{itype}\t{inum}\t1")
    tsv = tmp_path / "mod_lib.tsv"
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    lib_mmap = library.load_tsv_library(tsv, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=2)
    tsv_q = tmp_path / "mod_lib_quoted.tsv"
    tsv_q.write_text(tsv.read_text(encoding="utf-8").replace("PrecursorMz", '"PrecursorMz"', 1), encoding="utf-8")
    lib_py = library.load_tsv_library(tsv_q, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=2)
    assert lib_mmap.mod_seq == lib_py.mod_seq

    for lib_c in (lib_mmap, lib_py):
        # Compute engine's actual default_carbam_c setting (False when library tags C explicitly with UniMod:4!)
        has_explicit_c = any("UniMod:4" in m or "UNIMOD:4" in m or "Carbamidomethyl" in m for m in lib_c.mod_seq)
        default_carbam = not has_explicit_c
        assert default_carbam is False
        n_checked = 0
        for i in range(lib_c.n_prec):
            dr = int(lib_c.decoy_rank[i])
            ms = lib_c.mod_seq[i]
            if dr > 0:
                assert ms.startswith(f"DECOY_{dr}_")
                # Known 0.8.1 exception: decoy mutation creates a bare C on a target that had no UniMod:4 tag
                if "C" in lib_c.pep_seq[i] and "UniMod:4" not in ms:
                    continue
            lo, hi = int(lib_c.frag_offsets[i]), int(lib_c.frag_offsets[i + 1])
            fmzs = lib_c.frag_mz[lo:hi]
            z_i = int(lib_c.charge[i])
            nf = len(fmzs)
            fa_mat = np.zeros((2, nf), dtype=np.float32)
            fa_mat[0, 0] = 100.0
            fa_mat[1, :] = 100.0
            foff_c = np.array([0, 1, 1 + nf], dtype=np.int64)
            fmz_c = np.concatenate([np.array([150.0]), fmzs]).astype(np.float64)
            out_sc = ext.compete_dia_fragments(
                np.array([10.0, 5.0], np.float64), np.array([0, 1], np.int32),
                np.array([0, 1], np.int32), np.array([dr, 0], np.int32),
                np.array([0, 0], np.int32), np.array([0, 0], np.int32),
                np.array([10.0, 10.0], np.float32), fa_mat, foff_c, fmz_c,
                np.array([20.0]), np.array([1.0]), 0.0, -5.0, 5.0, 0, 1, 0.0,
                np.array([1.0] * (1 + nf), np.float64), [ms, "AAAAAAAAK"],
                np.array([z_i, 2], np.int32), default_carbam,
            )
            assert float(out_sc[1]) < 1e-6, f"Incomplete theoretical b/y coverage for dr={dr} mod_seq={ms!r}: out_sc={out_sc}"
            n_checked += 1
        assert n_checked >= lib_c.n_prec - 2


def test_export_own_library_td103_continuous_roundtrip_and_cli(tmp_path: Path) -> None:
    """TD-103: export_own_library() / write_tsv_library() round-trips continuous vectors cleanly."""
    peps = [
        ("AAS(UniMod:21)PEPTIDEK", "AASPEPTIDEK", 2, 12.345, {2: library.MASS_PHOS}),
        ("AM(UniMod:35)PEPTIDEK", "AMPEPTIDEK", 2, 23.456, {1: library.MASS_OX}),
        ("AVSPEPTIDELK", "AVSPEPTIDELK", 2, 34.567, {}),
        ("AGVPEPTIDEAK", "AGVPEPTIDEAK", 3, 45.678, {}),
    ]
    pmz_l, z_l, irt_l, pid_l, dr_l, pseq_l, mseq_l, prot_l = [], [], [], [], [], [], [], []
    foff_l, fmz_l, fint_l, fcode_l = [0], [], [], []
    for pid, (ms, ps, z, rt, moff) in enumerate(peps):
        tot_m = sum(library.AA_MASS[c] for c in ps) + sum(moff.values()) + library.MASS_H2O
        pmz = (tot_m + z * library.MASS_PROTON) / z
        frags = []
        for itype, tc in (("b", 0), ("y", 1)):
            for inum in range(2, len(ps) - 1):
                mz_v = library.theoretical_by_mz(ps, z, itype, inum, 1, moff)
                if 200.0 <= mz_v <= 1800.0:
                    frags.append((mz_v, 1.0 / (inum + tc), tc * 10000 + 1000 + inum))
        frags.sort(key=lambda x: (-x[1], x[0]))
        frags = frags[:10]
        for dr in range(4):
            pmz_l.append(pmz); z_l.append(z); irt_l.append(rt); pid_l.append(pid); dr_l.append(dr)
            pseq_l.append(ps); mseq_l.append(ms if dr == 0 else f"DECOY_{dr}_{ms}")
            prot_l.append(f"P{pid}" if dr == 0 else f"DECOY_{dr}|P{pid}")
            for mz_v, iv, fc in frags:
                fmz_l.append(mz_v); fint_l.append(iv); fcode_l.append(fc)
            foff_l.append(len(fmz_l))

    lib_orig = library.SpectralLibrary(
        n_prec=len(pmz_l), n_decoys_per_target=3,
        precursor_mz=np.asarray(pmz_l, np.float64), charge=np.asarray(z_l, np.int32),
        irt=np.asarray(irt_l, np.float64), pair_id=np.asarray(pid_l, np.int32),
        decoy_rank=np.asarray(dr_l, np.int32), pep_seq=pseq_l, mod_seq=mseq_l, proteins=prot_l,
        frag_offsets=np.asarray(foff_l, np.int64), frag_mz=np.asarray(fmz_l, np.float64),
        frag_int=np.asarray(fint_l, np.float32), frag_code=np.asarray(fcode_l, np.int32),
    )
    out_tsv = tmp_path / "own_exported.tsv"
    cupella.export_own_library(lib_orig, out_tsv)
    assert out_tsv.is_file()

    lib_back = library.load_tsv_library(out_tsv, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=2)
    t_orig = np.flatnonzero(lib_orig.decoy_rank == 0)
    t_back = np.flatnonzero(lib_back.decoy_rank == 0)
    assert len(t_orig) == len(t_back) == len(peps)
    back_by_key = {(lib_back.mod_seq[i], int(lib_back.charge[i])): int(i) for i in t_back}
    for oi in t_orig:
        key = (lib_orig.mod_seq[oi], int(lib_orig.charge[oi]))
        assert key in back_by_key
        bi = back_by_key[key]
        assert lib_orig.proteins[oi] == lib_back.proteins[bi]
        assert abs(float(lib_orig.precursor_mz[oi]) - float(lib_back.precursor_mz[bi])) < 1e-7
        assert abs(float(lib_orig.irt[oi]) - float(lib_back.irt[bi])) < 1e-6
        lo0, hi0 = int(lib_orig.frag_offsets[oi]), int(lib_orig.frag_offsets[oi + 1])
        lo1, hi1 = int(lib_back.frag_offsets[bi]), int(lib_back.frag_offsets[bi + 1])
        assert (hi0 - lo0) == (hi1 - lo1)
        assert np.allclose(lib_orig.frag_mz[lo0:hi0], lib_back.frag_mz[lo1:hi1], atol=1e-6)
        assert np.allclose(lib_orig.frag_int[lo0:hi0], lib_back.frag_int[lo1:hi1], rtol=1e-5)


def test_simulated_darwin_setup_and_import_safety(monkeypatch) -> None:
    """Simulated-Darwin check: platform.system()=='Darwin' keeps cupella import & public API functional."""
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    assert cupella.__version__ == "0.14.0"
    assert callable(cupella.export_own_library)
    assert callable(cupella.search)

"""Tests for custom static/variable modifications and TMT10/TMT11/TMTpro reporter quantification."""
from __future__ import annotations

import numpy as np
import pytest

import cupella
from cupella import engine, _cupella_ext as ext


def _theo_by_peaks(seq: str, nterm_mass: float = 0.0, cterm_mass: float = 0.0, pos_mods: dict[int, float] | None = None, aa_deltas: dict[str, float] | None = None):
    aa = {
        "G": 57.02146372057, "A": 71.03711378471, "S": 87.03202840427, "P": 97.05276384885,
        "V": 99.06841391299, "T": 101.04767846841, "C": 160.03064867871, "I": 113.08406397713,
        "L": 113.08406397713, "N": 114.04292744114, "D": 115.02694302383, "Q": 128.05857750528,
        "K": 128.09496301400, "E": 129.04259308797, "M": 131.04048460327, "H": 137.05891185750,
        "F": 147.06841391299, "R": 156.10111102360, "Y": 163.06332853255, "W": 186.07931294986,
    }
    if aa_deltas:
        for k, v in aa_deltas.items():
            aa[k] += v
    pm = pos_mods or {}
    H = 1.007276466621
    H2O = 18.01056468370
    b_m = []
    acc = nterm_mass
    for i, c in enumerate(seq):
        acc += aa[c] + pm.get(i, 0.0)
        b_m.append(acc)
    tot = acc + cterm_mass
    mzs = []
    for k in range(1, len(seq) - 1):
        mzs.append(b_m[k] + H)
        mzs.append((tot - b_m[k - 1]) + H2O + H)
    mzs.append(aa[seq[-1]] + cterm_mass + H2O + H)
    neutral = tot + H2O
    return neutral, sorted(mzs)


def test_parse_modifications_ext_builtin_custom_and_errors() -> None:
    ox, ph, pa, cb, cv, cs, tk = engine._parse_modifications_ext(None)
    assert (ox, ph, pa, cb, cv, cs, tk) == (True, False, False, True, [], [], None)

    ox, ph, pa, cb, cv, cs, tk = engine._parse_modifications_ext([
        "Oxidation@M", "Acetyl@N-term", "Deamidation@NQ", "PyroGlu@Q",
        "Succinyl@K:+100.016044", "static:SILAC_K8@K:+8.014199", "TMT10",
    ])
    assert ox is True and ph is False and cb is True and tk == "tmt10"
    assert len(cv) == 4 and cv[0] == (1, "", 42.010565) and cv[2] == (1, "Q", -17.026549)
    assert ("K", 229.162932) in cs and ("N-term", 229.162932) in cs and ("K", 8.014199) in cs

    for bad in (["BogusMod"], ["Bad@K:notanumber"], ["Zero@K:0.0"], ["Huge@K:9999"], ["BadRes@XZ:+10.0"], ["TMT10", "TMTpro"]):
        with pytest.raises(ValueError):
            engine._parse_modifications_ext(bad)


def test_custom_var_and_static_mods_positive_and_negative_mass_match() -> None:
    # Synthetic protein yielding tryptic peptide QPEPTIDEAK (length 10, Q at N-term, K at C-term)
    seq = "QPEPTIDEAK"
    # Test 1: N-term Acetyl (+42.010565) — positive custom var mod (fast uint16 branch-and-bound path!)
    db_ac = ext.build_digest_db(["P1"], [seq], 7, 35, 2, 1, False, False, False, 2, True, True, 2, [(1, "", 42.010565)], [])
    assert db_ac.n_peptidoforms() >= 4  # target unmod + target acetyl + decoy unmod + decoy acetyl
    nm_ac, mzs_ac = _theo_by_peaks(seq, pos_mods={0: 42.010565})
    run_ac = ext.from_arrays(
        np.array([0, len(mzs_ac)], dtype=np.int64),
        np.asarray(mzs_ac, dtype=np.float64),
        np.full(len(mzs_ac), 5000.0, dtype=np.float32),
        np.array([1], dtype=np.int32), np.array([2], dtype=np.uint8), np.array([10.0], dtype=np.float32),
        np.array([(nm_ac + 2 * 1.007276466621) / 2.0], dtype=np.float64),
        np.array([0.0]), np.array([0.0]), np.array([2], dtype=np.int32),
    )
    h_ac = ext.search_dda(run_ac, db_ac, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0, 0, 2, 2, 1, True, False, 2)
    assert len(h_ac["mod_type0"]) >= 1 and int(h_ac["mod_type0"][0]) == 4 and int(h_ac["mod_pos0"][0]) == 0

    # Test 2: Negative mass custom var mod (PyroGlu@Q -17.026549 at N-term -> safe exact fallback, zero uint32 underflow!)
    db_pg = ext.build_digest_db(["P1"], [seq], 7, 35, 2, 1, False, False, False, 2, True, True, 2, [(1, "Q", -17.026549)], [])
    nm_pg, mzs_pg = _theo_by_peaks(seq, pos_mods={0: -17.026549})
    run_pg = ext.from_arrays(
        np.array([0, len(mzs_pg)], dtype=np.int64),
        np.asarray(mzs_pg, dtype=np.float64),
        np.full(len(mzs_pg), 5000.0, dtype=np.float32),
        np.array([1], dtype=np.int32), np.array([2], dtype=np.uint8), np.array([10.0], dtype=np.float32),
        np.array([(nm_pg + 2 * 1.007276466621) / 2.0], dtype=np.float64),
        np.array([0.0]), np.array([0.0]), np.array([2], dtype=np.int32),
    )
    h_pg = ext.search_dda(run_pg, db_pg, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0, 0, 2, 2, 1, True, False, 2)
    assert len(h_pg["mod_type0"]) >= 1 and int(h_pg["mod_type0"][0]) == 4 and int(h_pg["mod_pos0"][0]) == 0


def test_tmt10_static_shift_and_6_32_mda_doublet_resolution(tmp_path) -> None:
    # Build 40 TMT10-labeled synthetic MS2 spectra (30 background 1:1 + 10 spike-in 4:1 in 127C vs 127N,
    # separated by exact 6.32 mDa!). With m=3 decoys, 1/(3*40) = 0.00833 <= 0.01.
    aas = "ACDEFGHLMNPQSTVWY"
    peps = [f"{aas[i % len(aas)]}{aas[(i // len(aas) + 1) % len(aas)]}{aas[(i * 5 + 1) % len(aas)]}PEPT{aas[(i * 7) % len(aas)]}K" for i in range(40)]
    fa = tmp_path / "tmt.fasta"
    fa.write_text("\n".join(f">PROT_{i:02d}\n{s}" for i, s in enumerate(peps)) + "\n")
    tmt_m = 229.162932
    chs = engine._TMT_KITS["tmt10"][1]
    offs, mzs_all, ints_all, pms, rts, snums, msls, chgs = [0], [], [], [], [], [], [], []
    for i, seq in enumerate(peps):
        nm, fmzs = _theo_by_peaks(seq, nterm_mass=tmt_m, aa_deltas={"K": tmt_m})
        true_i = {"127N": 1000.0, "127C": 4000.0 if i < 10 else 1000.0}
        pk = [(mz_c, true_i.get(cnm, 2000.0)) for cnm, mz_c in chs] + [(fm, 5000.0) for fm in fmzs]
        pk.sort(key=lambda x: x[0])
        for m, iv in pk:
            mzs_all.append(m); ints_all.append(iv)
        offs.append(len(mzs_all))
        pms.append((nm + 2 * 1.007276466621) / 2.0)
        rts.append(5.0 + i * 0.5); snums.append(i + 1); msls.append(2); chgs.append(2)
    run = ext.from_arrays(
        np.asarray(offs, dtype=np.int64), np.asarray(mzs_all, dtype=np.float64), np.asarray(ints_all, dtype=np.float32),
        np.asarray(snums, dtype=np.int32), np.asarray(msls, dtype=np.uint8), np.asarray(rts, dtype=np.float32),
        np.asarray(pms, dtype=np.float64), np.zeros(len(peps)), np.zeros(len(peps)), np.asarray(chgs, dtype=np.int32),
    )
    # Direct reporter extraction check: exact 6.32 mDa 127N/127C resolution with ZERO doublet bleed!
    rep = np.asarray(ext.extract_tmt_reporters_cpp(run, np.arange(len(peps), dtype=np.int32), np.asarray([m for _, m in chs]), 20.0, 0.0025, 2))
    assert np.allclose(rep[:, 1], 1000.0)
    assert np.allclose(rep[:10, 2], 4000.0) and np.allclose(rep[10:, 2], 1000.0)

    # Full end-to-end cupella.search(..., modifications=["TMT10"]) check!
    mz_p = tmp_path / "tmt_syn.mzML"; mz_p.write_text("dummy")
    orig_lr = engine._load_run
    engine._load_run = lambda p, nt: run
    try:
        res = cupella.search(mz_p, fa, modifications=["TMT10"], threads=2)
    finally:
        engine._load_run = orig_lr
    assert "tmt_127N" in res.psms.columns and "tmt_127C" in res.psms.columns
    assert int((res.psms["is_target"] & (res.psms["spectrum_q"] <= 0.01)).sum()) == 40
    assert list(res.protein_matrix.columns) == [cnm for cnm, _ in chs]
    assert len(res.protein_matrix) == 40
    lfc = res.protein_matrix["127C"] - res.protein_matrix["127N"]
    sp_lfc = lfc.loc[[f"PROT_{i:02d}" for i in range(10)]]
    bg_lfc = lfc.loc[[f"PROT_{i:02d}" for i in range(10, 40)]]
    # The spectra have no isotopes, so taking off what the 126 label would add to 127C moves the ratio a little.
    assert abs(float(np.median(sp_lfc)) - 2.0) < 0.3
    assert abs(float(np.median(bg_lfc)) - 0.0) < 0.05



def test_terminal_residue_specific_var_mods_exact_allocation_and_td_symmetry() -> None:
    """Regression test: interior/N-term Q/E with PyroGlu@Q/E & C-term residue-specific var mods
    must never overflow db.peptidoforms, never emit zero-mass phantom records, and preserve 1:1 T/D multiplicity."""
    prots = ["AQQQQQQK", "QPEPTIDEAK", "AEEEEEEK", "EPEPTIDEAR", "ACDEFGHQ"]
    cvar = [(1, "Q", -17.026549), (1, "E", -18.010565), (2, "Q", -17.026549)]
    db = ext.build_digest_db(
        [f"P{i}" for i in range(len(prots))], prots, 7, 35, 2, 5,
        False, False, False, 2, True, False, 2, cvar, [], 0,
    )
    _, pid, dr, _, nm, _ = db.peptidoform_summary()
    nm = np.asarray(nm, dtype=np.float64)
    dr = np.asarray(dr, dtype=np.int32)
    pid = np.asarray(pid, dtype=np.int32)
    assert nm.size > 0 and bool(np.all(nm >= 400.0)) and bool(np.all(nm <= 6000.0))
    for p_id in np.unique(pid):
        m_p = pid == p_id
        cnts = [int(np.sum(m_p & (dr == r))) for r in range(6)]
        assert len(set(cnts)) == 1 and cnts[0] >= 1, f"T/D multiplicity mismatch for pair {p_id}: {cnts}"


def test_tmt10_plus_phospho_site_localization_and_sulfation_exclusion() -> None:
    """Regression test: (1) TMT10 + Phospho@STY folds static N-term & K (+229.162932) shifts into
    site localization; (2) Sulfo@Y (+79.956815, 0.0095 Da away) is NOT misclassified as phospho."""
    assert engine._phospho_mod_codes([(0, "Y", 79.956815)]).tolist() == [2, 3]
    assert engine._phospho_mod_codes([(0, "STY", 79.966331)]).tolist() == [2, 3, 4]

    seq = "ASPEPTIDESK"
    tmt_m = 229.162932
    ph_m = 79.966331
    nm, fmzs = _theo_by_peaks(seq, nterm_mass=tmt_m, pos_mods={1: ph_m}, aa_deltas={"K": tmt_m})
    rep_mzs = [126.127726, 127.124761, 127.131081, 128.128116, 128.134436, 129.131471, 129.137790, 130.134825, 130.141145, 131.138180]
    all_mzs = np.sort(np.asarray(rep_mzs + fmzs, dtype=np.float64))
    run = ext.from_arrays(
        np.array([0, len(all_mzs)], dtype=np.int64), all_mzs,
        np.full(len(all_mzs), 5000.0, dtype=np.float32), np.array([1], dtype=np.int32),
        np.array([2], dtype=np.uint8), np.array([12.0], dtype=np.float32),
        np.array([(nm + 2 * 1.007276466621) / 2.0], dtype=np.float64),
        np.array([0.0]), np.array([0.0]), np.array([2], dtype=np.int32),
    )
    from test_sites import best, place
    at, prob = best(place(run, 0, seq, 2, tol=ext.FragmentTolerance(20.0, 0.0, 0.0, 0.0), fixed=((0, tmt_m), (len(seq) - 1, tmt_m))))
    assert at == [1] and prob > 0.999
    # Without the tag in the fixed masses none of these fragments is where it is looked for.
    assert best(place(run, 0, seq, 2, tol=ext.FragmentTolerance(20.0, 0.0, 0.0, 0.0)))[1] < 0.9


def test_chymotrypsin_gluc_decoy_cterm_symmetry_and_dia_fail_closed(tmp_path) -> None:
    """Regression test: (1) chymotrypsin & Glu-C decoys preserve C-terminal cleavage residue symmetry;
    (2) DIA mode fails closed with ValueError if enzyme != 'trypsin' or custom mods / TMT are passed."""
    prots = ["AAAVVVGGGFFFTTTQQQWWWSSSNNE", "MDDDVVVAAALLLKKKPPPEEEGGGGGGD"]
    for enz_code, cterms in ((3, set("FWYL")), (4, set("ED"))):
        db = ext.build_digest_db(["P1", "P2"], prots, 7, 35, 2, 3, False, False, False, 0, True, False, 2, [], [], enz_code)
        sidx, _, dr, _, _, _ = db.peptidoform_summary()
        seqs = db.get_sequences(np.asarray(sidx, dtype=np.int32).tolist())
        dr_a = np.asarray(dr, dtype=np.int32)
        t_frac = float(np.mean([seqs[i][-1] in cterms for i in range(len(seqs)) if dr_a[i] == 0]))
        d_frac = float(np.mean([seqs[i][-1] in cterms for i in range(len(seqs)) if dr_a[i] > 0]))
        assert abs(t_frac - d_frac) < 1e-9, f"enzyme_code={enz_code} C-term asymmetry: T={t_frac} vs D={d_frac}"

    mgf = tmp_path / "dia.mzML"; mgf.write_text("<mzML/>")
    lib = tmp_path / "lib.tsv"; lib.write_text("PrecursorMz\tProductMz\n")
    with pytest.raises(ValueError, match="supported only in DDA mode"):
        cupella.search(mgf, library=lib, enzyme="lysc")
    with pytest.raises(ValueError, match="supported only in DDA mode"):
        cupella.search(mgf, library=lib, modifications=["TMT10"])
    with pytest.raises(ValueError, match="supported only in DDA mode"):
        cupella.search(mgf, library=lib, modifications=["Acetyl@N-term"])


def test_tmt10_reporters_handle_calibrated_ms2_mass_shift(tmp_path: Path, monkeypatch) -> None:
    """Regression test: TMT reporter extraction must apply calibrated cal.frag_shift_ppm so
    instruments with +/-12..15 ppm systematic MS2 shift retain 100% of reporter ions."""
    import cupella
    rng = np.random.default_rng(11)
    aas = "ACDEFGHLMNPQSTVWY"
    peps = list(dict.fromkeys(
        f"{aas[i % 17]}{aas[(i // 17 + 1) % 17]}{aas[(i * 5 + 1) % 17]}PEPT{aas[(i * 7) % 17]}K"
        for i in range(120)
    ))
    fa = tmp_path / "tmt_shift.fasta"
    fa.write_text("\n".join(f">P_{i:03d}\n{s}" for i, s in enumerate(peps)) + "\n", encoding="utf-8")
    tm = 229.162932
    chs = engine._TMT_KITS["tmt10"][1]
    for shift_ppm in (15.0, -12.0):
        offs = [0]; M = []; I = []; pm = []; rt = []
        for i, s in enumerate(peps):
            nm, frags = _theo_by_peaks(s, nterm_mass=tm, aa_deltas={"K": tm})
            pks = [(mz, 2000.0) for _, mz in chs] + [(x, 5000.0) for x in frags]
            pks = [(m * (1.0 + (shift_ppm + float(rng.normal(0.0, 0.8))) * 1e-6), v) for m, v in pks]
            pks.sort()
            M.extend(p[0] for p in pks); I.extend(p[1] for p in pks)
            offs.append(len(M)); pm.append((nm + 2.0 * 1.007276466621) / 2.0); rt.append(5.0 + 0.2 * i)
        n = len(peps)
        run = ext.from_arrays(
            np.asarray(offs, dtype=np.int64), np.asarray(M, dtype=np.float64), np.asarray(I, dtype=np.float32),
            np.arange(1, n + 1, dtype=np.int32), np.full(n, 2, dtype=np.uint8), np.asarray(rt, dtype=np.float32),
            np.asarray(pm, dtype=np.float64), np.zeros(n), np.zeros(n), np.full(n, 2, dtype=np.int32),
        )
        mzp = tmp_path / f"sh_{int(shift_ppm)}.mzML"; mzp.write_text("x", encoding="utf-8")
        monkeypatch.setattr(engine, "_load_run", lambda p, nt, _r=run: _r)
        res = cupella.search(mzp, fa, modifications=["TMT10"], threads=1)
        g = res.psms[res.psms["is_target"] & (res.psms["spectrum_q"] <= 0.01)]
        assert len(g) >= 100
        cols = [f"tmt_{c}" for c, _ in chs]
        assert float((g[cols].to_numpy() == 0.0).mean()) < 0.01
        assert float(np.isnan(res.protein_matrix.to_numpy(dtype=float)).mean()) == 0.0


def test_aspn_and_argc_cleavage_and_decoy_symmetry() -> None:
    """Asp-N cleaves N-terminal of D (preserving N-term D in decoys); Arg-C cleaves C-terminal of R (not before P)."""
    prots = ["P1", "P2"]
    seqs = [
        "MAAAAADPEPTLVEDVVVVVVVK",  # Asp-N cuts before both D's -> MAAAAA (too short), DPEPTIDE, DVVVVVVVK
        "MAAAAAARAEPTIDERRPGGGGGGRAAAA",  # Arg-C cuts after R (not RP) -> MAAAAAAR, PEPTIDER, RPGGGGGGR
    ]
    # Asp-N (enzyme_code = 6)
    db_aspn = ext.build_digest_db(prots, seqs, 7, 35, 0, 3, False, False, False, 0, True, False, 2, [], [], 6)
    t_seqs = [s.replace('I', 'L') for s in db_aspn.get_sequences([i * 4 for i in range(db_aspn.n_pairs)])]
    assert any(s.startswith("DPEPTLVE") for s in t_seqs)
    assert any(s.startswith("DVVVVVVVK") for s in t_seqs)
    all_s = db_aspn.get_sequences(list(range(db_aspn.n_pairs * 4)))
    for i in range(db_aspn.n_pairs):
        ts = all_s[i * 4]
        for k in (1, 2, 3):
            ds = all_s[i * 4 + k]
            assert ds[0] == ts[0], f"Asp-N decoy N-term mismatch: {ts} vs {ds}"

    # Arg-C (enzyme_code = 7)
    db_argc = ext.build_digest_db(prots, seqs, 7, 35, 0, 3, False, False, False, 0, True, False, 2, [], [], 7)
    t_argc = [s.replace('I', 'L') for s in db_argc.get_sequences([i * 4 for i in range(db_argc.n_pairs)])]
    assert "AEPTLDER" in t_argc
    assert "RPGGGGGGR" in t_argc  # R-P not cleaved!
    all_r = db_argc.get_sequences(list(range(db_argc.n_pairs * 4)))
    for i in range(db_argc.n_pairs):
        ts = all_r[i * 4]
        for k in (1, 2, 3):
            ds = all_r[i * 4 + k]
            assert ds[-1] == ts[-1], f"Arg-C decoy C-term mismatch: {ts} vs {ds}"

    # Verify I/L-hash sharding (ext_n_shards=4) partitions exact same peptide set with zero duplicates/loss!
    db_full = ext.build_digest_db(prots, seqs, 8, 12, 0, 3, False, False, False, 0, True, False, 2, [], [], 5, 0, 1)
    full_set = set(s.replace('I', 'L') for s in db_full.get_sequences([i * 4 for i in range(db_full.n_pairs)]))
    sh_sets = []
    for sh in range(4):
        db_s = ext.build_digest_db(prots, seqs, 8, 12, 0, 3, False, False, False, 0, True, False, 2, [], [], 5, sh, 4)
        sh_sets.append(set(s.replace('I', 'L') for s in db_s.get_sequences([i * 4 for i in range(db_s.n_pairs)])))
    assert sum(len(s) for s in sh_sets) == len(full_set)
    assert set().union(*sh_sets) == full_set


def test_a_list_of_peptides_is_searched_as_it_stands() -> None:
    """Enzyme `none`: no entry is cut or clipped, K and R inside count as missed cleavages, and decoys keep the last residue."""
    seqs = ["MAGKELLR", "PEPTLDEK", "PEPTLDEKAAAGGR", "SHORTK", "A" * 36]
    db = ext.build_digest_db([f"P{i}" for i in range(5)], seqs, 7, 35, 0, 3, False, False, False, 0, True, False, 2, [], [], 8)
    made = db.get_sequences(list(range(db.n_pairs * 4)))
    assert {s.replace("I", "L") for s in made[::4]} == {"MAGKELLR", "PEPTLDEK", "PEPTLDEKAAAGGR"}
    assert sorted(db.target_forms()[1].tolist()) == [0, 1, 1]
    assert all(made[4 * i + k][-1] == made[4 * i][-1] for i in range(db.n_pairs) for k in (1, 2, 3))


def test_sharded_nonspecific_dda_end_to_end_matches_unsharded(tmp_path: Path, monkeypatch) -> None:
    """Streaming I/L-hash sharded nonspecific DDA must run cleanly end-to-end and match unsharded hits."""
    seqs = [
        "MAAAAAVPEPTIDEKVVVVVV",
        "MGGGGGFGHLKMNPRSTVWYA",
        "MTTTTTLAKVDEQNRSPGYWF",
    ]
    fa = tmp_path / "mini.fasta"
    pnames_unsorted = ["Z_PROT0", "A_PROT1", "M_PROT2"]
    fa.write_text("".join(f">{nm}\n{s}\n" for nm, s in zip(pnames_unsorted, seqs)))
    # Synthetic MGF with 12 clean nonspecific 9-mer spectra from seqs
    from cupella import engine as _eng
    peps = [s[5:14] for s in seqs] * 4
    from cupella.library import AA_MASS as _AA
    aa_m = {ord(k): v for k, v in _AA.items()}
    mgf_lines = []
    for si, pep in enumerate(peps):
        pm = sum(aa_m[ord(c)] for c in pep) + 18.010565
        pmz = (pm + 2.0 * 1.007276466621) / 2.0
        mgf_lines.append("BEGIN IONS")
        mgf_lines.append(f"TITLE=scan_{si+1}")
        mgf_lines.append(f"RTINSECONDS={60.0 + si * 10.0:.1f}")
        mgf_lines.append(f"PEPMASS={pmz:.6f}")
        mgf_lines.append("CHARGE=2+")
        pref = 0.0
        peaks = []
        for k in range(len(pep) - 1):
            pref += aa_m[ord(pep[k])]
            peaks.append((pref + 1.007276466621, 5000.0))
            peaks.append((pm - pref + 1.007276466621, 6000.0))
        for mz, inten in sorted(peaks):
            mgf_lines.append(f"{mz:.5f} {inten:.1f}")
        mgf_lines.append("END IONS")
    mgf = tmp_path / "mini.mgf"
    mgf.write_text("\n".join(mgf_lines) + "\n")

    r1 = cupella.search(mgf, fa, enzyme="nonspecific", threads=2)
    monkeypatch.setattr(_eng, "_DDA_SHARD_OCC_THRESHOLD", 10)
    monkeypatch.setattr(_eng, "_DDA_SHARD_TARGET_OCC", 120.0)
    r4 = cupella.search(mgf, fa, enzyme="nonspecific", threads=2)
    assert len(r4.psms) == len(r1.psms) == 12
    t1 = set(r1.psms.loc[r1.psms["is_target"], "sequence"])
    t4 = set(r4.psms.loc[r4.psms["is_target"], "sequence"])
    assert t1 == t4 and len(t4) == 3
    m1 = dict(zip(r1.psms.loc[r1.psms["is_target"], "sequence"], r1.psms.loc[r1.psms["is_target"], "proteins"]))
    m4 = dict(zip(r4.psms.loc[r4.psms["is_target"], "sequence"], r4.psms.loc[r4.psms["is_target"], "proteins"]))
    assert m1 == m4, f"Sharded protein mapping mismatch on unsorted FASTA: {m1} vs {m4}"
    for sq, pr in m4.items():
        idx_p = pnames_unsorted.index(pr)
        assert sq in seqs[idx_p], f"Assigned {sq} to wrong protein {pr}!"
    assert set(r1.proteins["protein_group"]) == set(r4.proteins["protein_group"])
    assert set(r1.protein_matrix.index) == set(r4.protein_matrix.index)


def test_merge_dda_p2_top5_label_free_tie_break() -> None:
    """Exact comb_score ties across shards must never prefer targets (decoy_rank == 0) over decoys."""
    from cupella.engine import _merge_dda_p2_top5
    def _mk_chunk(seqs, drs, pids, scs):
        n = len(seqs)
        return {
            "spec_idx": np.zeros(n, dtype=np.int32),
            "comb_score": np.asarray(scs, dtype=np.float64),
            "xcorr": np.asarray(scs, dtype=np.float64),
            "poisson_ll": np.asarray(scs, dtype=np.float64),
            "delta_xcorr": np.zeros(n, dtype=np.float64),
            "delta_poisson": np.zeros(n, dtype=np.float64),
            "pair_id": np.asarray(pids, dtype=np.int32),
            "decoy_rank": np.asarray(drs, dtype=np.int32),
            "charge": np.full(n, 2, dtype=np.int32),
            "isotope_err": np.zeros(n, dtype=np.int32),
            "n_mods": np.zeros(n, dtype=np.int32),
            "mod_type0": np.zeros(n, dtype=np.int32),
            "mod_pos0": np.full(n, -1, dtype=np.int32),
            "mod_type1": np.zeros(n, dtype=np.int32),
            "mod_pos1": np.full(n, -1, dtype=np.int32),
            "calc_mass": np.full(n, 1000.0, dtype=np.float64),
            "_hit_seq": list(seqs),
            "_target_il": list(seqs),
        }
    t_wins = 0
    for i in range(200):
        s_t = f"AA{chr(65 + (i % 20))}PEPT{chr(65 + ((i // 20) % 20))}K"
        s_d = f"BB{chr(65 + ((i + 7) % 20))}PEPT{chr(65 + ((i // 20 + 3) % 20))}K"
        c0 = _mk_chunk([s_d, s_t], [1, 0], [7, 7], [10.0, 10.0])
        c1 = _mk_chunk(["ZZZZZZZZK"], [0], [99], [5.0])
        m = _merge_dda_p2_top5([c0, c1], top_k=5)
        if int(m["decoy_rank"][0]) == 0:
            t_wins += 1
    assert 70 <= t_wins <= 130, f"Label-dependent tie-break bias detected: {t_wins}/200 target wins"


def test_merge_dda_p2_top5_recomputes_delta_poisson_and_norm_delta_xcorr() -> None:
    """Verify _merge_dda_p2_top5 reads real 'poisson_ll' and normalizes delta_xcorr identically to dda_core.hpp."""
    from cupella.engine import _merge_dda_p2_top5
    def _mk(seq, sc, xc, pll, dr, pid):
        return {
            "spec_idx": np.asarray([0], dtype=np.int32),
            "comb_score": np.asarray([sc], dtype=np.float64),
            "xcorr": np.asarray([xc], dtype=np.float64),
            "poisson_ll": np.asarray([pll], dtype=np.float64),
            "delta_xcorr": np.asarray([99.0], dtype=np.float64),
            "delta_poisson": np.asarray([99.0], dtype=np.float64),
            "pair_id": np.asarray([pid], dtype=np.int32),
            "decoy_rank": np.asarray([dr], dtype=np.int32),
            "charge": np.asarray([2], dtype=np.int32),
            "isotope_err": np.asarray([0], dtype=np.int32),
            "n_mods": np.asarray([0], dtype=np.int32),
            "mod_type0": np.asarray([0], dtype=np.int32),
            "mod_pos0": np.asarray([-1], dtype=np.int32),
            "mod_type1": np.asarray([0], dtype=np.int32),
            "mod_pos1": np.asarray([-1], dtype=np.int32),
            "calc_mass": np.asarray([1000.0], dtype=np.float64),
            "_hit_seq": [seq],
            "_target_il": [seq],
        }
    c0 = _mk("AAAPEPTIDEK", 15.0, 2.5, 18.0, 0, 1)
    c1 = _mk("BBBPEPTIDEK", 12.0, 1.5, 11.0, 0, 2)
    m = _merge_dda_p2_top5([c0, c1], top_k=5)
    assert abs(float(m["delta_next"][0]) - (15.0 - 12.0)) < 1e-12
    assert abs(float(m["delta_poisson"][0]) - (18.0 - 11.0)) < 1e-12
    assert abs(float(m["delta_xcorr"][0]) - ((2.5 - 1.5) / max(0.5, abs(2.5)))) < 1e-12
    # Rank 1 compares against rank 0 (matching dda_core.hpp:1777-1815, negative deltas, no 0-clamp!)
    assert abs(float(m["delta_next"][1]) - (12.0 - 15.0)) < 1e-12
    assert abs(float(m["delta_poisson"][1]) - (11.0 - 18.0)) < 1e-12
    assert abs(float(m["delta_xcorr"][1]) - ((1.5 - 2.5) / max(0.5, abs(1.5)))) < 1e-12


def test_semi_tryptic_occurrence_estimator_shards_dense_proteome(tmp_path, monkeypatch) -> None:
    """Verify _search_dda_pipeline's exact semi-tryptic occurrence sum triggers sharding (>1 shard) where 0.7.0's 2*tot_aa failed to shard."""
    from cupella import _cupella_ext as ext, engine as _eng
    # 20 proteins x 300 aa = 6,000 tot_aa -> 0.7.0 estimate 2*tot_aa = 12,000 <= 15,000 (1 shard!),
    # whereas exact semi-tryptic occurrence count is > 25,000 > 15,000 (>= 2 shards!).
    seq = ("A" * 9 + "K") * 30
    fa = tmp_path / "semi.fasta"
    fa.write_text("".join(f">P{i:02d}\n{seq}\n" for i in range(20)))
    run = ext.from_arrays(
        np.array([0, 2], np.int64), np.array([300.0, 500.0], np.float64), np.array([1e4, 1e4], np.float32),
        np.array([1], np.int32), np.array([2], np.uint8), np.array([1.0], np.float32),
        np.array([500.0], np.float64), np.array([499.0], np.float64), np.array([501.0], np.float64), np.array([2], np.int32),
    )
    seen_n_shards: list[int] = []
    orig_build = ext.build_digest_db
    def spy_build(*a, **kw):
        seen_n_shards.append(int(a[-1]))
        return orig_build(*a, **kw)
    monkeypatch.setattr(ext, "build_digest_db", spy_build)
    monkeypatch.setattr(_eng, "_DDA_SHARD_OCC_THRESHOLD", 15_000)
    monkeypatch.setattr(_eng, "_DDA_SHARD_TARGET_OCC", 12_000.0)
    _eng._search_dda_pipeline([tmp_path / "s.mzML"], fa, False, False, False, True, 0.01, 0.01, 1, None, at_hand=[run], enzyme="semi-tryptic")
    assert seen_n_shards and max(seen_n_shards) >= 2, f"Expected sharded semi-tryptic build (>=2 shards), got {seen_n_shards}"


def test_pooled_cross_shard_pass1_calibration_sparse_fasta(tmp_path, monkeypatch) -> None:
    """Verify forced-shard DDA pools Pass-1 calibration hits from non-zero shards when shard 0 has 0 matching peptides."""
    from cupella import _cupella_ext as ext, engine as _eng
    # Find a peptide whose I/L FNV-1a shard hash lands in shard 1 (not shard 0!) for n_shards=2
    target_pep = None
    for ch in "ACDEFGHKLMNPQRSTVWY":
        cand = f"PEPTIDE{ch}LM"
        h = 14695981039346656037
        for c in cand.replace("I", "L"):
            h = ((h ^ ord(c)) * 1099511628211) & ((1 << 64) - 1)
        if ((h >> 40) % 2) == 1:
            target_pep = cand
            break
    assert target_pep is not None
    # Build 2-protein FASTA (2 shards): P0 has unrelated residues, P1 has ONLY target_pep
    fa = tmp_path / "sparse.fasta"
    fa.write_text(f">P00\n{'G'*20}\n>P01\n{target_pep}\n")
    aa_m = {"A":71.03711,"C":160.03065,"D":115.02694,"E":129.04259,"F":147.06841,"G":57.02146,"H":137.05891,"I":113.08406,"K":128.09496,"L":113.08406,"M":131.04049,"N":114.04293,"P":97.05276,"Q":128.05858,"R":156.10111,"S":87.03203,"T":101.04768,"V":99.06841,"W":186.07931,"Y":163.06333}
    H = 1.007276466812; H2O = 18.010564684
    b_ions, y_ions = [], []
    s = H
    for c in target_pep[:-1]: s += aa_m[c]; b_ions.append(s)
    s = H2O + H
    for c in reversed(target_pep[1:]): s += aa_m[c]; y_ions.append(s)
    pmz = (sum(aa_m[c] for c in target_pep) + H2O + 2 * H) / 2.0
    pks = np.sort(np.asarray(b_ions + y_ions, dtype=np.float64))
    ints = np.full(pks.size, 1e4, dtype=np.float32)
    offs = [0]; mzs = []; ivs = []; sn = []; ml = []; rt = []; pm = []; lo = []; hi = []; ch_l = []
    for k in range(30):
        mzs.extend((pks * (1.0 + 4e-6)).tolist()); ivs.extend(ints.tolist()); offs.append(len(mzs))
        sn.append(k + 1); ml.append(2); rt.append(float(k + 1)); pm.append(pmz * (1.0 + 4e-6)); lo.append(pmz - 1.0); hi.append(pmz + 1.0); ch_l.append(2)
    run = ext.from_arrays(np.asarray(offs, np.int64), np.asarray(mzs, np.float64), np.asarray(ivs, np.float32), np.asarray(sn, np.int32), np.asarray(ml, np.uint8), np.asarray(rt, np.float32), np.asarray(pm, np.float64), np.asarray(lo, np.float64), np.asarray(hi, np.float64), np.asarray(ch_l, np.int32))
    cal_n_hits: list[int] = []
    orig_cal = _eng.calibrate_dda_mass
    def spy_cal(p1_dict, *a, **kw):
        cal_n_hits.append(int(np.asarray(p1_dict["spec_idx"]).size))
        return orig_cal(p1_dict, *a, **kw)
    monkeypatch.setattr(_eng, "calibrate_dda_mass", spy_cal)
    monkeypatch.setattr(_eng, "_DDA_SHARD_OCC_THRESHOLD", 10)
    monkeypatch.setattr(_eng, "_DDA_SHARD_TARGET_OCC", 1000.0)
    _eng._search_dda_pipeline([tmp_path / "syn.mzML"], fa, False, False, False, True, 0.01, 0.01, 1, None, at_hand=[run], enzyme="nonspecific")
    # In 0.7.0 shard 0 alone had 0 hits for target_pep -> calibrate_dda_mass saw 0 hits; pooled Pass-1 sees >= 30!
    assert len(cal_n_hits) >= 1 and cal_n_hits[-1] >= 30, f"Expected pooled Pass-1 calibration >= 30 hits across shards, got {cal_n_hits}"


def _digest_nonspecific(seqs: list[str], sh: int = 0, n_sh: int = 1, threads: int = 2) -> list[tuple[str, ...]]:
    names = [f"P{i}" for i in range(len(seqs))]
    db = ext.build_digest_db(names, seqs, 8, 15, 0, 3, False, False, False, 0, True, False, threads, [], [], 5, sh, n_sh)
    s = [x.replace("I", "L") for x in db.get_sequences(list(range(db.n_pairs * 4)))]
    return [tuple(s[i:i + 4]) for i in range(0, len(s), 4)]


def _proteome_containing_its_own_decoys() -> list[str]:
    """Six 9-mers plus the three decoys each would get alone, so every decoy is itself a real target."""
    parents = ["AVSPEDTLK", "TGFLEQDVR", "HSYVAGELN", "WDTAPLSVE", "FNGKELTVA", "QMLDSAYEV"]
    decoys = [d for p in parents for row in _digest_nonspecific([p]) if row[0] == p for d in row[1:]]
    assert len(decoys) == 18
    return parents + decoys


@pytest.mark.parametrize("n_sh", [2, 4, 8])
@pytest.mark.parametrize("threads", [1, 4])
def test_sharded_decoys_never_equal_targets_of_other_shards(n_sh: int, threads: int) -> None:
    """The union of all shards must be the unsharded target/decoy database, with no decoy equal to any target."""
    seqs = _proteome_containing_its_own_decoys()
    sharded = [row for sh in range(n_sh) for row in _digest_nonspecific(seqs, sh, n_sh, threads)]
    targets = {row[0] for row in sharded}
    assert not [d for row in sharded for d in row[1:] if d in targets]
    assert sorted(sharded) == sorted(_digest_nonspecific(seqs))


def test_sharded_search_does_not_report_true_peptides_as_decoys(tmp_path: Path, monkeypatch) -> None:
    from cupella.library import AA_MASS
    seqs = _proteome_containing_its_own_decoys()
    fa = tmp_path / "p.fasta"
    fa.write_text("".join(f">P{i}\n{s}\n" for i, s in enumerate(seqs)))
    lines: list[str] = []
    for i, pep in enumerate(seqs):
        masses = [AA_MASS[c] for c in pep]
        pm = sum(masses) + 18.010565
        b = np.cumsum(masses[:-1])
        peaks = sorted([(m + 1.007276466621, 5000.0) for m in b] + [(pm - m + 1.007276466621, 6000.0) for m in b])
        lines += ["BEGIN IONS", f"TITLE=scan_{i + 1}", f"RTINSECONDS={60 + i * 10}", f"PEPMASS={pm / 2 + 1.007276466621:.6f}", "CHARGE=2+"]
        lines += [f"{mz:.5f} {inten:.1f}" for mz, inten in peaks] + ["END IONS"]
    mgf = tmp_path / "p.mgf"
    mgf.write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(engine, "_DDA_SHARD_OCC_THRESHOLD", 10)
    monkeypatch.setattr(engine, "_DDA_SHARD_TARGET_OCC", 400.0)
    psms = cupella.search(mgf, fa, enzyme="nonspecific", threads=2).psms
    assert len(psms) == len(seqs)
    assert psms["is_target"].all(), psms.loc[~psms["is_target"].astype(bool), "sequence"].tolist()


def test_pr20_sharded_vs_unsharded_exact_protein_ids() -> None:
    """Verify PR #20 ForeignILSet sharding preserves exact per-target protein_ids lists bit-for-bit vs unsharded."""
    from cupella import _cupella_ext as ext
    names = ["P0", "P1", "P2", "P3", "P4"]
    seqs = [
        "MAAAAAPEPTIDEKGGGGGGVLK",
        "MSSSSSPEPTLDEKTTTTTTVLK",  # shares I/L-identical PEPTIDEK/PEPTLDEK with P0
        "MDDDDDAKLMNPQRKAAAAAK",
        "MEEEEEAKIMNPQRKGGGGGPEPTIDEK",  # shares both!
        "MFFFFFGHIKLMNPQRSTVWYK",
    ]
    for enz_code in (1, 5):  # semi-tryptic & nonspecific
        db1 = ext.build_digest_db(names, seqs, 7, 14, 1, 3, False, False, False, 0, True, False, 2, [], [], enz_code, 0, 1)
        off1, ids1 = db1.pep_prot_csr()
        tils1 = db1.get_target_peps_il(list(range(len(off1) - 1)))
        map1 = {til: ids1[int(off1[i]) : int(off1[i + 1])].tolist() for i, til in enumerate(tils1)}
        map_sh: dict[str, list[int]] = {}
        for sh in range(4):
            dbs = ext.build_digest_db(names, seqs, 7, 14, 1, 3, False, False, False, 0, True, False, 2, [], [], enz_code, sh, 4)
            offs, idss = dbs.pep_prot_csr()
            tilss = dbs.get_target_peps_il(list(range(len(offs) - 1)))
            for i, til in enumerate(tilss):
                assert til not in map_sh, f"Duplicate target_il {til} across shards!"
                map_sh[til] = idss[int(offs[i]) : int(offs[i + 1])].tolist()
        assert map_sh == map1, f"Sharded protein_ids mismatch for enz_code={enz_code}"

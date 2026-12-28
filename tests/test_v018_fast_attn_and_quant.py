"""Tests for v0.18.0 fast zero-libm SpecAttnModel (L<=127, 512 KB stack) and antisymmetric frustrated-cycle normalization."""
from __future__ import annotations

import threading
import numpy as np
import pandas as pd

from cupella import _cupella_ext as ext
from cupella.quant import _shortest_interval_mode_1d, delayed_normalize_runs


def test_spec_attn_rational_gelu_gradients_match_finite_differences() -> None:
    """Analytical backprop through [4/4] rational GELU & W_T-transposed 4-token GEMM matches central finite differences."""
    err = float(ext.spec_attn_grad_fd_error())
    assert err < 0.015, f"max_grad_fd_error = {err}"


def test_spec_attn_handles_long_peptide_and_512kb_thread_stack(tmp_path) -> None:
    """IonBatch::predict and SpecAttnModel run safely on L=80 (>64) peptides inside a 512 KB worker thread stack."""
    from test_mixture import MASS, PROTON, _masses, _Mzml
    from cupella.mixture import fit_spectrum_models, match_table

    rng = np.random.default_rng(1801)
    aa = "ADEFGHIKLMNPQRSTVWY"
    long_pep = "".join(aa[i % len(aa)] for i in range(79)) + "K"   # length 80 (> 64, <= 127)
    peps = ["".join(rng.choice(list(aa[:-2]), size=int(rng.integers(9, 20)))) + "K" for _ in range(460)]
    peps.append(long_pep)
    masses = _masses(tmp_path)
    aa_m = dict(MASS); aa_m["C"] = 103.009184505 + 57.02146372057; aa_m["I"] = aa_m["L"]
    mzml = _Mzml()
    rows = []
    for k in range(1100):
        p = long_pep if k == 0 else peps[int(rng.integers(len(peps)))]
        z = 2 if (k % 2 == 0) else 3
        L = len(p)
        pref = np.cumsum([aa_m[c] for c in p])
        tot = float(pref[-1])
        mzs, ints = [], []
        for b in range(1, L):
            mzs.append(float(pref[b - 1] + PROTON)); ints.append(float(200.0 + 30.0 * (b % 5)))
            mzs.append(float(tot - pref[b - 1] + 18.010564684 + PROTON)); ints.append(float(400.0 + 40.0 * ((L - b) % 7)))
        ord_i = np.argsort(mzs)
        mzml.fragment(1.0 + 0.02 * k, (tot + 18.010564684 + z * PROTON) / z, z, 1.0,
                      np.asarray(mzs, float)[ord_i], np.asarray(ints, float)[ord_i])
        rows.append(dict(spec_idx=k, sequence=p, charge=z, mod_type0=0, mod_type1=0, mod_pos0=-1, mod_pos1=-1))
    mzml_p = tmp_path / "long_attn.mzML"; mzml.write(mzml_p); run = ext.read_mzml(str(mzml_p), 2)
    df = pd.DataFrame(rows)
    score = np.full(len(df), 10.0)
    hit = np.ones(len(df), dtype=bool)
    gid = np.array([hash(s) & 0x7FFFFFFF for s in df["sequence"]], dtype=np.uint64)
    mod_mass = np.zeros(128, dtype=np.float64)
    tol = ext.FragmentTolerance(20.0, 0.02, 0.0, 0.0)
    models, fold = fit_spectrum_models(run, df, score, hit, gid, mod_mass, masses, tol, 2, use_attention=True)

    # Execute predict_strongest + agreement inside a 512 KB stack worker thread (macOS default pthread stack size)!
    box: dict[str, object] = {}
    old_ss = threading.stack_size(512 * 1024)
    try:
        def worker() -> None:
            mt = match_table(df.iloc[:16], mod_mass)
            sh, cd = models.predict_strongest(mt, fold[:16], 100.0, 2000.0, 12, 1)
            ag = models.agreement(run, mt, fold[:16], None, 1)
            box["sh_ok"] = bool(np.all(np.isfinite(sh)) and (cd[0] > 0).sum() >= 4 and np.all(np.isfinite(ag)))

        th = threading.Thread(target=worker)
        th.start()
        th.join()
    finally:
        threading.stack_size(old_ss)
    assert box.get("sh_ok") is True


def test_mode_strict_antisymmetry_and_frustrated_subproteome_triangle() -> None:
    """0.0-ULP antisymmetry mode(-x) == -mode(x), run-permutation invariance, and frustrated partial-overlap protection."""
    rng = np.random.default_rng(202618)
    for _ in range(300):
        arr = rng.choice([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], size=int(rng.integers(3, 60)))
        assert _shortest_interval_mode_1d(arr) == -_shortest_interval_mode_1d(-arr)

    # Frustrated triangle: Run 0 & Run 1 share 20,000 full-proteome features with true shift 0.0;
    # Run 2 is a 1,000-feature partial sub-proteome with inconsistent shift +1.5 vs Run 0 and -2.4 vs Run 1.
    r0 = np.concatenate([rng.normal(0.0, 0.15, 15000), rng.normal(1.0, 0.20, 4000), rng.normal(-4.3, 0.7, 750), rng.normal(-5.0, 0.08, 250)])
    r1 = np.concatenate([rng.normal(0.0, 0.15, 15000), rng.normal(0.0, 0.20, 4000), rng.normal(-2.3, 0.22, 750), np.full(250, np.nan)])
    r2 = np.concatenate([np.full(19000, np.nan), rng.normal(0.0, 0.18, 750), rng.normal(-6.5, 0.08, 250)])
    df = pd.DataFrame({"r0": r0, "r1": r1, "r2": r2})
    _, sh_fwd = delayed_normalize_runs(df)
    _, sh_perm = delayed_normalize_runs(df[["r2", "r1", "r0"]])
    assert abs((sh_fwd["r0"] - sh_fwd["r1"]) - (sh_perm["r0"] - sh_perm["r1"])) < 1e-11
    assert abs(sh_fwd["r0"] - sh_fwd["r1"]) < 0.04


def test_mode_nan_inf_and_homogeneous_scale_equivariance() -> None:
    """_shortest_interval_mode_1d ignores NaN/Inf safely and obeys mode(a * x) == a * mode(x) down to a = 1e-13."""
    x_clean = np.array([1.0, 1.1, 1.2, 5.0, 6.0], dtype=np.float64)
    x_dirty = np.array([1.0, np.nan, 1.1, np.inf, 1.2, -np.inf, 5.0, 6.0], dtype=np.float64)
    m_clean = _shortest_interval_mode_1d(x_clean)
    assert abs(_shortest_interval_mode_1d(x_dirty) - m_clean) < 1e-12
    assert np.isnan(_shortest_interval_mode_1d(np.array([np.nan, np.nan, np.nan, np.nan])))

    rng = np.random.default_rng(1802)
    base = np.concatenate([rng.normal(1.2, 0.08, 120), rng.normal(3.5, 0.4, 80)])
    m1 = _shortest_interval_mode_1d(base)
    for scale in (1e-13, 1e-6, 1e6):
        ms = _shortest_interval_mode_1d(base * scale)
        assert abs(ms - m1 * scale) <= 1e-11 * abs(m1 * scale)


def test_relatives_nonstandard_amino_acids_and_wide_tolerance(tmp_path) -> None:
    """SpectrumModels.relatives handles non-standard amino acids (U, X) and >1.0 Da fragment tolerances cleanly."""
    from test_mixture import MASS, PROTON, _masses, _Mzml
    from cupella.mixture import fit_spectrum_models, match_table

    masses = _masses(tmp_path)
    mzml = _Mzml()
    seqs = ["PEPTUDEK", "AAXAAK", "ACDEFGHK", "LMNPQRSTK"] * 60
    rows = []
    for k, s in enumerate(seqs):
        mzs = np.array([175.119, 300.16, 450.22, 600.31, 750.40], dtype=np.float64)
        ints = np.array([300.0, 500.0, 800.0, 400.0, 250.0], dtype=np.float32)
        mzml.fragment(1.0 + 0.02 * k, 500.25, 2, 1.0, mzs, ints)
        rows.append(dict(spec_idx=k, sequence=s, charge=2, mod_type0=0, mod_type1=0, mod_pos0=-1, mod_pos1=-1))
    mzml_p = tmp_path / "rel_u_x.mzML"
    mzml.write(mzml_p)
    run = ext.read_mzml(str(mzml_p), 2)
    df = pd.DataFrame(rows)
    mod_mass = np.zeros(16, dtype=np.float64)
    tol_wide = ext.FragmentTolerance(20.0, 1.5, 0.0, 0.0)
    models, fold = fit_spectrum_models(
        run, df, np.full(len(df), 5.0), np.ones(len(df), dtype=bool),
        np.arange(len(df), dtype=np.uint64), mod_mass, masses, tol_wide, 2, use_attention=False,
    )
    mt = match_table(df.iloc[:8], mod_mass)
    out = models.relatives(
        run, mt, fold[:8], np.full(8, 998.5), np.ones(8, dtype=np.uint8),
        [0.0, 1.0, 0.0, 1.0, 1.0, 0.5], [0.0, 5.0, 0.05, 20.0], [-0.1, -2.0, -3.0, -4.0], None, 2,
    )
    assert out.shape == (8, 9)
    assert np.all(np.isfinite(out[:, 7:]))

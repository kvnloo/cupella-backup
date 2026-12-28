"""Verification of the C++20 multi-head self-attention spectrum predictor (spec_attn.hpp)."""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from cupella import _cupella_ext as ext
from cupella.mixture import fit_spectrum_models, match_table
from test_mixture import MASS, PROTON, _fragments, _masses, _Mzml, _peptides


def test_spec_attn_analytical_gradient_matches_finite_differences() -> None:
    """Analytical backward_sample matches float32 central finite differences across all transformer layers and loss terms."""
    err = ext.spec_attn_grad_fd_error()
    assert np.isfinite(err)
    assert err < 0.015, f"max relative float32 FD gradient error {err:.6f} >= 0.015"


def test_spec_attn_trains_deterministically_and_beats_or_matches_baseline(tmp_path: pathlib.Path) -> None:
    """1 thread and 4 threads produce bit-identical IEEE-754 predictions and improve spectral angle on structured fragmentation."""
    rng = np.random.default_rng(17)
    peps = _peptides(rng, 1200)
    mzml = _Mzml()
    rows = []
    for k, seq in enumerate(peps):
        z = 2 if (k % 3 != 0) else 3
        has_pro = "P" in seq[1:-1]
        pro_idx = seq.index("P", 1, len(seq) - 1) if has_pro else -1
        has_n_basic = seq[0] in ("R", "H", "K") or seq[1] in ("R", "H", "K")
        spec_peaks: list[tuple[float, float]] = []
        pref = 0.0
        aa_m = dict(MASS); aa_m['C'] = 103.009184505 + 57.02146372057
        tot = sum(aa_m[c] for c in seq)
        for b in range(1, len(seq)):
            pref += aa_m[seq[b - 1]]
            b_mz = pref + PROTON
            y_mz = tot - pref + 18.010564684 + PROTON
            yb = 1.0 + (8.0 if (b == pro_idx and has_n_basic) else (2.5 if b == pro_idx else 0.4))
            bb = 0.8 + (3.0 if (not has_n_basic and b == 2) else 0.2)
            spec_peaks.append((b_mz, bb))
            spec_peaks.append((y_mz, yb))
        spec_peaks.sort(key=lambda t: t[0])
        mz_a = np.array([m_ for m_, _ in spec_peaks], dtype=np.float64)
        in_a = np.array([v_ for _, v_ in spec_peaks], dtype=np.float32)
        mzml.fragment(1.0 + 0.05 * k, (tot + 18.010564684 + z * PROTON) / z, z, 1.0, mz_a, in_a)
        rows.append({
            "spec_idx": k, "sequence": seq, "charge": z,
            "mod_pos0": -1, "mod_type0": 0, "mod_pos1": -1, "mod_type1": 0,
        })

    mzml_p = tmp_path / "attn_test.mzML"
    mzml.write(mzml_p)
    run = ext.read_mzml(str(mzml_p), 2)
    df = pd.DataFrame(rows)
    scores = np.linspace(10.0, 1.0, len(df), dtype=np.float64)
    train_mask = np.ones(len(df), dtype=bool)
    gid = np.arange(len(df), dtype=np.uint64)
    mod_mass = np.zeros(8, dtype=np.float64)
    masses = _masses(tmp_path)
    tol = ext.FragmentTolerance(20.0, 0.02, 0.0, 0.0)

    m1, f1 = fit_spectrum_models(run, df, scores, train_mask, gid, mod_mass, masses, tol, n_threads=1, use_attention=True)
    m4, f4 = fit_spectrum_models(run, df, scores, train_mask, gid, mod_mass, masses, tol, n_threads=4, use_attention=True)
    mt = match_table(df, mod_mass)
    a1 = m1.agreement(run, mt, f1, None, 1)
    a4 = m4.agreement(run, mt, f4, None, 4)
    assert np.array_equal(a1, a4), f"1t vs 4t max diff {np.max(np.abs(a1 - a4))}"
    inf = m1.info()
    assert any(d["attn_valid"] for d in inf), f"expected attn_valid on long-range interaction fixture, got {inf}"
    for d in inf:
        if d["attn_valid"]:
            assert 0.0 < d["attn_alpha"] <= 1.0 and d["blend_angle_end"] >= d["attn_angle_start"] - 1e-3

"""Regression tests for v0.8.0 C++20 core mathematical & numerical invariants."""
from __future__ import annotations

import math
import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella.calibration import fit_error_core

PROTON = 1.007276466621
WATER = 18.01056468403
OX_MASS = 15.99491461957
AA = {
    "P": 97.05276384885,
    "E": 129.04259308797,
    "T": 101.04767846841,
    "I": 113.08406397713,
    "D": 115.02694302383,
    "K": 128.09496301400,
    "M": 131.04048491299,
}


def test_protein_groups_duplicate_links_merge_and_no_phantom_weight() -> None:
    """Duplicate (peptide, protein) CSR links must merge indistinguishable proteins and leave zero phantom residual weight."""
    # 1. Indistinguishable proteins: P0 maps to [p0, p0], P1 maps to [p0] -> must merge into [0, 1].
    off_a = np.array([0, 3], dtype=np.int64)
    prot_a = np.array([0, 0, 1], dtype=np.int32)
    w_a = np.array([0.9], dtype=np.float64)
    h_a = np.array([10, 20], dtype=np.uint64)
    rk_a = np.array([0, 1], dtype=np.int32)
    g_of_a, mem_a, goff_a = ext.infer_protein_groups(off_a, prot_a, w_a, h_a, rk_a, [0])
    assert len(goff_a) - 1 == 1
    assert mem_a.tolist() == [0, 1]
    assert g_of_a.tolist() == [0]

    # 2. Phantom residual weight after P0 covers duplicated Pep 0:
    #    Pep 0 (w=1.0): P0, P1, P1; Pep 1,2 (w=0.95 each): P0 -> P0 wins first covering {0,1,2}.
    #    Remaining: P1 has {3} (w=0.55), P2 has {3,4} (w=1.45) -> P2 must win second and claim shared razor Pep 3.
    off_c = np.array([0, 3, 4, 5, 7, 8], dtype=np.int64)
    prot_c = np.array([0, 1, 1, 0, 0, 1, 2, 2], dtype=np.int32)
    w_c = np.array([1.0, 0.95, 0.95, 0.55, 0.90], dtype=np.float64)
    h_c = np.array([10, 20, 30], dtype=np.uint64)
    rk_c = np.array([0, 1, 2], dtype=np.int32)
    g_of_c, mem_c, goff_c = ext.infer_protein_groups(off_c, prot_c, w_c, h_c, rk_c, [0, 1, 2, 3, 4])
    groups_c = [mem_c[goff_c[i] : goff_c[i + 1]].tolist() for i in range(len(goff_c) - 1)]
    assert groups_c == [[0], [2]]
    assert groups_c[int(g_of_c[3])] == [2]

    # 3. Randomized duplicate-invariance parity against deduplicated CSR across 40 peptides and 18 proteins.
    rng = np.random.default_rng(20261224)
    n_pep, n_prot = 40, 18
    w_r = rng.uniform(0.1, 1.0, size=n_pep)
    h_r = rng.integers(1, 2**62, size=n_prot, dtype=np.uint64)
    rk_r = rng.permutation(n_prot).astype(np.int32)
    off_u, ids_u = [0], []
    off_d, ids_d = [0], []
    for _ in range(n_pep):
        prots = np.sort(rng.choice(n_prot, size=int(rng.integers(1, 5)), replace=False)).astype(np.int32)
        ids_u.extend(prots.tolist())
        off_u.append(len(ids_u))
        dup = np.repeat(prots, rng.integers(1, 4, size=prots.size))
        rng.shuffle(dup)
        ids_d.extend(dup.tolist())
        off_d.append(len(ids_d))
    obs = list(range(n_pep))
    res_u = ext.infer_protein_groups(np.array(off_u, np.int64), np.array(ids_u, np.int32), w_r, h_r, rk_r, obs)
    res_d = ext.infer_protein_groups(np.array(off_d, np.int64), np.array(ids_d, np.int32), w_r, h_r, rk_r, obs)
    for a, b in zip(res_u, res_d):
        np.testing.assert_array_equal(a, b)


def _reference_error_core_em(err: np.ndarray, window: float) -> tuple[float, float, float]:
    e = np.sort(err[np.isfinite(err)])
    n = e.size
    k = max(5, n // 10)
    bj = int(np.argmin(e[k:] - e[:-k]))
    c = 0.5 * (e[bj] + e[bj + k])
    s = max((e[bj + k] - e[bj]) * 4.0, 1e-3 * window)
    ch = 0.5
    inv_s2p = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(200):
        z = (e - c) / s
        core = (1.0 - ch) * inv_s2p / s * np.exp(-0.5 * z * z)
        bg = ch / (2.0 * window)
        w = core / np.maximum(1e-300, core + bg)
        tot = float(np.sum(w))
        if not (tot > 1e-300):
            s = max(s, 1e-3 * window)
            ch = 1.0 - 1e-6
            break
        cn = float(np.sum(w * e)) / tot
        sn = max(math.sqrt(float(np.sum(w * (e - cn) ** 2)) / tot), 1e-3 * window)
        chn = float(np.clip(1.0 - tot / n, 1e-6, 1.0 - 1e-6))
        done = abs(sn - s) <= 1e-6 * sn and abs(cn - c) <= 1e-6 * sn and abs(chn - ch) <= 1e-6
        c, s, ch = cn, sn, chn
        if done:
            break
    return c, s, ch


def test_fit_error_core_converges_all_parameters_when_spread_at_floor() -> None:
    """fit_error_core EM must converge centre and chance even when spread hits the 1e-3*window floor on iteration 0."""
    rng = np.random.default_rng(123)
    window = 50.0
    err = np.concatenate([
        rng.normal(0.0, 0.001, size=102),
        rng.normal(0.19, 0.01, size=600),
        rng.uniform(-window, window, size=298),
    ])
    c_got, s_got, ch_got = fit_error_core(err, window)
    c_ref, s_ref, ch_ref = _reference_error_core_em(err, window)
    assert c_got == pytest.approx(c_ref, rel=1e-7, abs=1e-7)
    assert s_got == pytest.approx(s_ref, rel=1e-7, abs=1e-7)
    assert ch_got == pytest.approx(ch_ref, rel=1e-7, abs=1e-7)
    # Full EM must unpin spread above floor and capture the 600+102 core (chance ~ 0.30, not premature 0.36+).
    assert s_got > 0.06
    assert ch_got < 0.31

    # Pure floor-pinned core: spread stays at 0.05 on every iteration, yet centre & chance must converge past iter 0.
    rng2 = np.random.default_rng(7)
    err_pin = np.concatenate([
        rng2.normal(10.00, 0.001, size=205),
        rng2.normal(10.06, 0.005, size=500),
        rng2.uniform(-window, window, size=1295),
    ])
    got2 = fit_error_core(err_pin, window)
    ref2 = _reference_error_core_em(err_pin, window)
    assert got2 == pytest.approx(ref2, rel=1e-7, abs=1e-7)
    assert fit_error_core(rng2.permutation(err_pin), window) == got2


def test_rough_peaks_fixed_point_disjoint_under_positive_shift() -> None:
    """Competing peaks in rough_peaks must remain strictly disjoint in quantized fixed-point units when shift_ppm > 0."""
    db = ext.build_digest_db(["P0"], ["PEPTIDEK"], 6, 20, 0, 1, False, False, False, 0, True, False, 1, [], [], 0, 0, 1)
    _, _, dr_db, _, mass_db, _ = db.peptidoform_summary()
    tgt_pf = int(np.flatnonzero(dr_db == 0)[0])
    pep_mass = float(mass_db[tgt_pf])
    pref = np.cumsum([AA[c] for c in "PEPTIDEK"])
    b2, b3 = pref[1] + PROTON, pref[2] + PROTON
    y3 = (pref[-1] - pref[4]) + WATER + PROTON

    k_fixed = 262144.0
    shift_ppm = 20.0
    unshift = 1.0 / (1.0 + shift_ppm * 1e-6)
    # Tile::build accumulates fixed(residue) per residue plus fixed(PROTON).
    b3_fix = sum(int(x * k_fixed + 0.5) for x in (AA["P"], AA["E"], AA["P"], PROTON))
    # Place stronger peak m0 so its right edge rounds to b3_fix; previously right(m0)+1/k_fixed ALSO rounded to b3_fix
    # because (1/k_fixed) * unshift < 1/k_fixed when shift_ppm > 0.
    r_obs = ((b3_fix - 0.49999) / k_fixed) / unshift
    m0 = r_obs - 0.02
    m1_near = r_obs + 0.005
    m1_far = r_obs + 0.03

    pmz = pep_mass / 2.0 + PROTON
    base_mzs = [b2 * (1.0 + shift_ppm * 1e-6), y3 * (1.0 + shift_ppm * 1e-6), 600.0, 700.0, 800.0, 900.0]
    base_ints = [5000.0, 5000.0, 100.0, 100.0, 100.0, 100.0]

    def _pack(extra_mzs: list[float], extra_ints: list[float]) -> tuple[np.ndarray, np.ndarray]:
        pairs = sorted(zip(base_mzs + extra_mzs, base_ints + extra_ints), key=lambda kv: kv[0])
        return np.array([p[0] for p in pairs], np.float64), np.array([p[1] for p in pairs], np.float32)

    mz_a, in_a = _pack([m0, m1_near], [8000.0, 4000.0])
    mz_b, in_b = _pack([m0, m1_far], [8000.0, 4000.0])
    run = ext.from_arrays(
        np.array([0, mz_a.size, mz_a.size + mz_b.size], dtype=np.int64),
        np.concatenate([mz_a, mz_b]),
        np.concatenate([in_a, in_b]),
        np.array([1, 2], dtype=np.int32),
        np.array([2, 2], dtype=np.uint8),
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([pmz, pmz]),
        np.zeros(2),
        np.zeros(2),
        np.array([2, 2], dtype=np.int32),
    )
    settings = ext.SearchSettings(20.0, 0.0, 0.0, 0.02, shift_ppm, 0.0, 0, 0, 2, 2, False, 0.0, 0.0, 0.0)
    unm = ext.Unmixed(run, [0, 1], [2, 2], [pmz, pmz])
    rough = ext.rough_search(run, db, settings, unm, 1)
    sc_a = [sc for sc, pf, _, _ in rough.candidates(0) if pf == tgt_pf][0]
    sc_b = [sc for sc, pf, _, _ in rough.candidates(1) if pf == tgt_pf][0]
    # A weaker neighbor that does not own b3 must NOT double-count b3 (previously jumped by +3.81).
    assert sc_a == pytest.approx(sc_b, abs=1e-4)


@pytest.mark.parametrize("shift_ppm", [0.0, 20.0, -20.0])
def test_rough_peaks_fixed_point_disjoint_touching_windows(shift_ppm: float) -> None:
    """Separate peak windows whose edges round to the same fixed-point cell must not double-count ions at 0/+20/-20 ppm."""
    db = ext.build_digest_db(["P0"], ["PEPTIDEK"], 6, 20, 0, 1, False, False, False, 0, True, False, 1, [], [], 0, 0, 1)
    _, _, dr_db, _, mass_db, _ = db.peptidoform_summary()
    tgt_pf = int(np.flatnonzero(dr_db == 0)[0])
    pep_mass = float(mass_db[tgt_pf])
    pref = np.cumsum([AA[c] for c in "PEPTIDEK"])
    b2 = pref[1] + PROTON
    y3 = (pref[-1] - pref[4]) + WATER + PROTON

    k_fixed = 262144.0
    b3_fix = sum(int(x * k_fixed + 0.5) for x in (AA["P"], AA["E"], AA["P"], PROTON))
    scale = 1.0 + shift_ppm * 1e-6
    # Two windows that do not overlap in continuous Da, but whose right/left edges round to the same fixed-point cell b3_fix.
    strong = ((b3_fix - 0.3) / k_fixed) * scale - 0.02
    weak = ((b3_fix + 0.3) / k_fixed) * scale + 0.02
    pmz = pep_mass / 2.0 + PROTON
    base_mzs = [b2 * scale, y3 * scale, 600.0, 700.0, 800.0, 900.0]
    base_ints = [5000.0, 5000.0, 100.0, 100.0, 100.0, 100.0]

    def _pack(extra_mzs: list[float], extra_ints: list[float]) -> tuple[np.ndarray, np.ndarray]:
        pairs = sorted(zip(base_mzs + extra_mzs, base_ints + extra_ints), key=lambda kv: kv[0])
        return np.array([p[0] for p in pairs], np.float64), np.array([p[1] for p in pairs], np.float32)

    mz_a, in_a = _pack([strong, weak], [8000.0, 4000.0])
    mz_b, in_b = _pack([strong, weak + 0.03], [8000.0, 4000.0])
    run = ext.from_arrays(
        np.array([0, mz_a.size, mz_a.size + mz_b.size], dtype=np.int64),
        np.concatenate([mz_a, mz_b]),
        np.concatenate([in_a, in_b]),
        np.array([1, 2], dtype=np.int32),
        np.array([2, 2], dtype=np.uint8),
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([pmz, pmz]),
        np.zeros(2),
        np.zeros(2),
        np.array([2, 2], dtype=np.int32),
    )
    settings = ext.SearchSettings(20.0, 0.0, 0.0, 0.02, shift_ppm, 0.0, 0, 0, 2, 2, False, 0.0, 0.0, 0.0)
    unm = ext.Unmixed(run, [0, 1], [2, 2], [pmz, pmz])
    rough = ext.rough_search(run, db, settings, unm, 1)
    sc_a = [sc for sc, pf, _, _ in rough.candidates(0) if pf == tgt_pf][0]
    sc_b = [sc for sc, pf, _, _ in rough.candidates(1) if pf == tgt_pf][0]
    assert sc_a == pytest.approx(sc_b, abs=1e-4)


@pytest.mark.parametrize(
    "var_ox_m,custom_mods,mod_code,mod_delta",
    [
        (True, [], 1, OX_MASS),
        (False, [(2, "M", -48.003371)], 4, -48.003371),
    ],
)
def test_cterm_variable_mod_y1_in_rough_and_full_search(
    var_ox_m: bool, custom_mods: list[tuple[int, str, float]], mod_code: int, mod_delta: float
) -> None:
    """Both rough_search and full_search must include variable modifications on the C-terminal residue in y1."""
    db = ext.build_digest_db(
        ["P0"], ["PEPTIDEM"], 6, 20, 0, 1, var_ox_m, False, False, 1, True, False, 1, custom_mods, [], 0, 0, 1
    )
    _, _, dr_m, _, mass_m, _ = db.peptidoform_summary()
    _, mkind_m = db.peptidoform_modifications()
    mod_pf = int(np.flatnonzero((dr_m == 0) & (mkind_m[:, 0] == mod_code))[0])
    mod_mass = float(mass_m[mod_pf])

    y1_unmod = AA["M"] + WATER + PROTON
    y1_mod = AA["M"] + mod_delta + WATER + PROTON
    pref = np.cumsum([AA[c] for c in "PEPTIDEM"])
    pref[-1] += mod_delta
    b2, b3 = pref[1] + PROTON, pref[2] + PROTON
    y2 = (pref[-1] - pref[5]) + WATER + PROTON
    y3 = (pref[-1] - pref[4]) + WATER + PROTON
    pmz = mod_mass / 2.0 + PROTON

    base_m = [b2, b3, y2, y3, 650.0, 750.0, 850.0, 950.0]
    base_i = [5000.0, 5000.0, 5000.0, 5000.0, 50.0, 50.0, 50.0, 50.0]

    def _spec(y1_mz: float) -> tuple[np.ndarray, np.ndarray]:
        pairs = sorted(zip(base_m + [y1_mz], base_i + [9000.0]), key=lambda kv: kv[0])
        return np.array([p[0] for p in pairs], np.float64), np.array([p[1] for p in pairs], np.float32)

    m0, i0 = _spec(y1_mod)
    m1, i1 = _spec(y1_unmod)
    run = ext.from_arrays(
        np.array([0, m0.size, m0.size + m1.size], dtype=np.int64),
        np.concatenate([m0, m1]),
        np.concatenate([i0, i1]),
        np.array([1, 2], dtype=np.int32),
        np.array([2, 2], dtype=np.uint8),
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([pmz, pmz]),
        np.zeros(2),
        np.zeros(2),
        np.array([2, 2], dtype=np.int32),
    )
    settings = ext.SearchSettings(20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0, 0, 2, 2, False, 0.0, 0.0, 0.0)
    unm = ext.Unmixed(run, [0, 1], [2, 2], [pmz, pmz])
    rough = ext.rough_search(run, db, settings, unm, 1)
    hits = ext.full_search(run, db, settings, unm, rough, 0, 2, 5, 1)

    rs_mod = [sc for sc, pf, _, _ in rough.candidates(0) if pf == mod_pf][0]
    rs_unmod = [sc for sc, pf, _, _ in rough.candidates(1) if pf == mod_pf][0]
    fs_mod = float(hits["poisson_ll"][(hits["query_idx"] == 0) & (hits["pf_idx"] == mod_pf)][0])
    fs_unmod = float(hits["poisson_ll"][(hits["query_idx"] == 1) & (hits["pf_idx"] == mod_pf)][0])
    assert rs_mod > rs_unmod + 3.0
    assert fs_mod > fs_unmod + 5.0


def test_dda_surprise_taylor_matches_exact_across_rate_boundary() -> None:
    """Fast-path surprise = -log(1 - exp(-r)) in SpectrumScorer::count must agree with exact log(-expm1(-r)) at r ~ 0.02."""
    db = ext.build_digest_db(["P0"], ["PEPTIDEK"], 6, 20, 0, 1, False, False, False, 0, True, False, 1, [], [], 0, 0, 1)
    _, _, dr_db, _, mass_db, _ = db.peptidoform_summary()
    tgt_pf = int(np.flatnonzero(dr_db == 0)[0])
    pep_mass = float(mass_db[tgt_pf])
    pref = np.cumsum([AA[c] for c in "PEPTIDEK"])
    b2, b3, b4 = pref[1] + PROTON, pref[2] + PROTON, pref[3] + PROTON
    y3 = (pref[-1] - pref[4]) + WATER + PROTON
    y6 = (pref[-1] - pref[1]) + WATER + PROTON  # ~716.34 Da -> bin 7
    pmz = pep_mass / 2.0 + PROTON

    # Put 50 kept peaks in bin 7 (700..800 Da) so density = 50.25 / 100 = 0.5025 peaks/Da.
    # At y6 = 716.34 Da, 2 * 716.34 * ppm * 1e-6 * 0.5025 = 0.01999 at ppm = 27.77 (fast path) and 0.02001 at ppm = 27.80 (exact path).
    bin7_noise = np.linspace(701.0, 799.0, 49)
    bin7_noise = bin7_noise[np.abs(bin7_noise - y6) > 0.5][:49]
    mzs = np.sort(np.concatenate([[b2, b3, b4, y3, y6], bin7_noise]))
    ints = np.full(mzs.size, 5000.0, dtype=np.float32)
    run = ext.from_arrays(
        np.array([0, mzs.size], dtype=np.int64),
        mzs,
        ints,
        np.array([1], dtype=np.int32),
        np.array([2], dtype=np.uint8),
        np.array([1.0], dtype=np.float32),
        np.array([pmz]),
        np.zeros(1),
        np.zeros(1),
        np.array([2], dtype=np.int32),
    )

    def _poisson_at_ppm(ppm: float) -> float:
        s = ext.SearchSettings(20.0, 0.0, ppm, 0.0, 0.0, 0.0, 0, 0, 2, 2, False, 0.0, 0.0, 0.0)
        unm = ext.Unmixed(run, [0], [2], [pmz])
        r = ext.rough_search(run, db, s, unm, 1)
        h = ext.full_search(run, db, s, unm, r, 0, 1, 5, 1)
        return float(h["poisson_ll"][h["pf_idx"] == tgt_pf][0])

    # Exact derivative of poisson_ll wrt ppm across the 0.02 rate threshold is smooth (~ -0.05/ppm -> delta ~ -0.001 over 0.03 ppm);
    # the wrong +r^2/24 sign injected a +3.3e-5 discontinuity per matched ion across rate = 0.02.
    p_lo = _poisson_at_ppm(27.77)
    p_hi = _poisson_at_ppm(27.80)
    # Compute exact reference delta between ppm=27.77 and ppm=27.80 directly from CleanPeaks density.
    # Both ppm values keep identical peaks; verify continuity against exact -log(-expm1(-r)) formula.
    dens = {int(m // 100): (int(np.sum((mzs >= 100 * int(m // 100)) & (mzs < 100 * (int(m // 100) + 1)))) + 0.25) / 100.0 for m in [b2, b3, b4, y3, y6]}
    all_ions = [pref[k] + PROTON for k in range(1, 7)] + [(pref[-1] - pref[k]) + WATER + PROTON for k in range(0, 6)] + [AA["K"] + WATER + PROTON]
    lo_m, hi_m = float(mzs[0] - 1.0), float(mzs[-1] + 1.0)
    matched_set = {b2, b3, b4, y3, y6}

    def _exact_poisson(ppm: float) -> float:
        ev = 0.0
        for mz in all_ions:
            if mz < lo_m or mz > hi_m:
                continue
            b = int(mz // 100)
            d = dens.get(b, 0.25 / 100.0)
            r = 2.0 * mz * ppm * 1e-6 * d
            ch = max(1e-9, min(0.999999, -math.expm1(-min(r, 50.0))))
            surp = -math.log(ch)
            mw = 1.0 if b in dens else 0.5
            pen = surp * ch * mw
            if any(abs(mz - mm) <= mz * ppm * 1e-6 for mm in matched_set):
                ev += surp * 1.0 - pen
            else:
                ev -= pen
        return ev

    assert abs(p_lo - _exact_poisson(27.77)) < 2e-6
    assert abs(p_hi - _exact_poisson(27.80)) < 2e-6


def test_nonfinite_intensity_sanitized_across_v080_kernels() -> None:
    """NaN/Inf/non-positive peak intensities must not poison spectrum_model, elution_spectra, mass_errors, or compete_dia_fragments."""
    db = ext.build_digest_db(["P0"], ["PEPTIDEK"], 6, 20, 0, 1, False, False, False, 0, True, False, 1, [], [], 0, 0, 1)
    _, _, dr_db, _, mass_db, _ = db.peptidoform_summary()
    pmz = float(mass_db[int(np.flatnonzero(dr_db == 0)[0])]) / 2.0 + PROTON
    pref = np.cumsum([AA[c] for c in "PEPTIDEK"])
    b2, b3 = pref[1] + PROTON, pref[2] + PROTON
    y3 = (pref[-1] - pref[4]) + WATER + PROTON
    masses = db.residue_masses()
    tol = ext.FragmentTolerance(20.0, 0.0, 0.0, 0.0)

    # 1. spectrum_model: NaN background peak & +inf matched peak must yield finite agreement and dispersion matching clean spectra.
    run_clean = ext.from_arrays(
        np.array([0, 3], dtype=np.int64),
        np.array([b2, b3, y3], dtype=np.float64),
        np.array([5000.0, 5000.0, 5000.0], dtype=np.float32),
        np.array([1], dtype=np.int32),
        np.array([2], dtype=np.uint8),
        np.array([1.0], dtype=np.float32),
        np.array([pmz]),
        np.zeros(1),
        np.zeros(1),
        np.array([2], dtype=np.int32),
    )
    run_nan = ext.from_arrays(
        np.array([0, 4], dtype=np.int64),
        np.array([b2, b3, y3, 555.0], dtype=np.float64),
        np.array([5000.0, 5000.0, 5000.0, float("nan")], dtype=np.float32),
        np.array([1], dtype=np.int32),
        np.array([2], dtype=np.uint8),
        np.array([1.0], dtype=np.float32),
        np.array([pmz]),
        np.zeros(1),
        np.zeros(1),
        np.array([2], dtype=np.int32),
    )
    run_inf = ext.from_arrays(
        np.array([0, 4], dtype=np.int64),
        np.array([b2 - 1e-4, b2, b3, y3], dtype=np.float64),
        np.array([float("inf"), 5000.0, 5000.0, 5000.0], dtype=np.float32),
        np.array([1], dtype=np.int32),
        np.array([2], dtype=np.uint8),
        np.array([1.0], dtype=np.float32),
        np.array([pmz]),
        np.zeros(1),
        np.zeros(1),
        np.array([2], dtype=np.int32),
    )
    mt = ext.MatchTable([0, 0], ["PEPTIDEK", "PEPTIDEK"], [2, 2], np.full((2, 2), -1, dtype=np.int16), np.zeros((2, 2), dtype=np.float64))
    tr, hd, fd = np.array([1, 1], dtype=np.uint8), np.array([0, 0], dtype=np.uint8), np.array([0, 1], dtype=np.int32)
    m_c = ext.fit_spectrum_models(run_clean, mt, tr, hd, fd, 2, masses, tol, 1)
    m_n = ext.fit_spectrum_models(run_nan, mt, tr, hd, fd, 2, masses, tol, 1)
    m_i = ext.fit_spectrum_models(run_inf, mt, tr, hd, fd, 2, masses, tol, 1)
    a_c = m_c.agreement(run_clean, mt, fd, None, 1)
    a_n = m_n.agreement(run_nan, mt, fd, None, 1)
    a_i = m_i.agreement(run_inf, mt, fd, None, 1)
    assert np.all(np.isfinite(a_n)) and np.all(np.isfinite(a_i))
    assert math.isfinite(m_i.info()[0]["dispersion"])
    np.testing.assert_array_equal(a_n, a_c)
    np.testing.assert_array_equal(a_i, a_c)

    # 2. elution_spectra: +inf spike in same tolerance window as valid b2 peak must be ignored, preserving b2 elution.
    run_el = ext.from_arrays(
        np.array([0, 2, 5, 7], dtype=np.int64),
        np.array([b2, b3, b2 - 1e-4, b2, b3, b2, b3], dtype=np.float64),
        np.array([100.0, 100.0, float("inf"), 500.0, 500.0, 100.0, 100.0], dtype=np.float32),
        np.array([1, 2, 3], dtype=np.int32),
        np.array([2, 2, 2], dtype=np.uint8),
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
        np.array([pmz] * 3),
        np.full(3, 400.0),
        np.full(3, 500.0),
        np.array([2] * 3, dtype=np.int32),
    )
    mt_e = ext.MatchTable([1], ["PEPTIDEK"], [2], np.full((1, 2), -1, dtype=np.int16), np.zeros((1, 2), dtype=np.float64))
    esp, eag, epr = ext.elution_spectra(run_el, mt_e, masses, tol, 200.0, 1800.0, 1, 1.0, 1)
    assert len(esp.to_dict()["mz"]) == 2
    assert float(eag[0]) == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.isfinite(epr))

    # 3. fragment_mass_errors: NaN, +inf, and <= 0 intensity peaks must be skipped in favor of finite positive peaks.
    run_me = ext.from_arrays(
        np.array([0, 4], dtype=np.int64),
        np.array([b2 - 6e-4, b2 - 3e-4, b2, b2 + 4e-4], dtype=np.float64),
        np.array([float("nan"), float("inf"), 5000.0, 0.0], dtype=np.float32),
        np.array([1], dtype=np.int32),
        np.array([2], dtype=np.uint8),
        np.array([1.0], dtype=np.float32),
        np.array([pmz]),
        np.zeros(1),
        np.zeros(1),
        np.array([2], dtype=np.int32),
    )
    mt_m = ext.MatchTable([0], ["PEPTIDEK"], [2], np.full((1, 2), -1, dtype=np.int16), np.zeros((1, 2), dtype=np.float64))
    _, errs = ext.fragment_mass_errors(run_me, mt_m, masses, 20.0, 0.0)
    assert errs.size == 1
    assert float(errs[0]) == pytest.approx(0.0, abs=1e-12)

    # 4. compete_dia_fragments: NaN/Inf fragment areas must be treated as absent, not bypass competition.
    for bad in (float("nan"), float("inf")):
        fa = np.array([[1000.0, 1000.0, 0.0], [800.0, 800.0, bad]], dtype=np.float64)
        sc = ext.compete_dia_fragments(
            np.array([10.0, 8.0], dtype=np.float64),
            np.array([0, 1], dtype=np.int32),
            np.array([0, 1], dtype=np.int32),
            np.array([0, 0], dtype=np.int32),
            np.array([0, 0], dtype=np.int32),
            np.array([0, 0], dtype=np.int32),
            np.array([10.0, 10.0], dtype=np.float32),
            fa,
            np.array([0, 3, 6], dtype=np.int64),
            np.array([400.0, 500.0, 600.0, 400.0, 500.0, 700.0], dtype=np.float64),
            np.array([15.0], dtype=np.float64),
            np.array([0.5], dtype=np.float64),
            1.0,
            0.0,
            10.0,
            0,
            1,
            0.0,
            None,
        )
        assert sc[0] == pytest.approx(10.0)
        assert sc[1] < -0.5, f"Expected fully-claimed precursor with {bad} third slot to be penalized, got {sc[1]}"

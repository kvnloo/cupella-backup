"""The library that a DIA run makes for itself: mass calibration, elution spectra, retention times, groups, and the whole route."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_mixture import C13, MASS, PROTON, WATER, _fasta, _fragments, _Mzml, _peptides

import cupella
from cupella import _cupella_ext as ext
from cupella import engine
from cupella.calibration import fit_error_core, fit_rt_model
from cupella.fdr import assign_group_folds, sequence_cv_group_ids
from cupella.own_library import already_met, complete_groups, elution_width, form_signatures, unmodified

OXIDATION = 15.99491461957


def _reference_core(e: np.ndarray, window: float, centre: float, spread: float, chance: float) -> tuple[float, float, float]:
    """Maximum likelihood of a normal core on a uniform background, by plain EM from the true values."""
    for _ in range(5000):
        core = (1 - chance) * np.exp(-0.5 * ((e - centre) / spread) ** 2) / (spread * np.sqrt(2 * np.pi))
        w = core / (core + chance / (2 * window))
        centre, chance = float((w * e).sum() / w.sum()), float(1 - w.mean())
        spread = float(np.sqrt((w * (e - centre) ** 2).sum() / w.sum()))
    return centre, spread, chance


@pytest.mark.parametrize("n, chance, spread, centre, window", [
    (1500, 0.7, 2.2, 1.0, 40.0), (400, 0.8, 3.0, -2.0, 40.0), (3000, 0.3, 8.0, 5.0, 40.0), (1000, 0.6, 0.12, 0.03, 0.55), (4000, 0.05, 1.5, 0.0, 20.0),
])
def test_true_mass_errors_are_found_among_chance_matches(n: int, chance: float, spread: float, centre: float, window: float) -> None:
    for seed in range(6):
        rng = np.random.default_rng(seed)
        error = np.where(rng.random(n) < chance, rng.uniform(-window, window, n), rng.normal(centre, spread, n))
        got = fit_error_core(error, window)
        want = _reference_core(error, window, centre, spread, chance)
        assert got[0] == pytest.approx(want[0], abs=0.01 * spread)
        assert got[1:] == pytest.approx(want[1:], rel=0.01)
        assert fit_error_core(rng.permutation(error), window) == pytest.approx(got, rel=1e-6, abs=1e-6)


def _dia_run(rng: np.random.Generator, n_cycles: int, windows: list[tuple[float, float]], n_peaks: int) -> tuple:
    """A small run held in arrays: survey scan and one fragment spectrum per window in every cycle."""
    rows, off, mz, intensity = [], [0], [], []
    for c in range(n_cycles):
        for w, (lo, hi) in enumerate([(0.0, 0.0), *windows]):
            m = np.sort(rng.uniform(150, 1600, n_peaks))
            mz.append(m); intensity.append(rng.exponential(30, n_peaks)); off.append(off[-1] + n_peaks)
            rows.append((1 if w == 0 else 2, c * 0.05 + w * 0.001, lo, hi))
    return rows, np.array(off), mz, intensity


def _as_run(rows: list, off: np.ndarray, mz: list, intensity: list):
    level, rt, lo, hi = (np.array(x) for x in zip(*rows))
    return ext.from_arrays(
        np.concatenate([[0], np.cumsum([m.size for m in mz])]).astype(np.int64), np.concatenate(mz), np.concatenate(intensity).astype(np.float32), np.arange(1, len(rows) + 1, dtype=np.int32),
        level.astype(np.uint8), rt.astype(np.float32), 0.5 * (lo + hi), lo.astype(np.float64), hi.astype(np.float64), np.zeros(len(rows), dtype=np.int32),
    )


def _ions(seq: str, charge: int, lo: float, hi: float) -> list[float]:
    prefix = np.cumsum([MASS[a] for a in seq])
    out = []
    for f in (1, 2) if charge >= 3 else (1,):
        out += [(prefix[k] + f * PROTON) / f for k in range(len(seq) - 1)]
        out += [(prefix[-1] - prefix[k] + WATER + f * PROTON) / f for k in range(len(seq) - 1)]
    return [m for m in out if lo <= m <= hi]


def test_elution_spectra_equal_a_plain_reference() -> None:
    rng = np.random.default_rng(3)
    windows = [(400.0, 500.0), (500.0, 600.0), (600.0, 700.0)]
    rows, off, mz, intensity = _dia_run(rng, 40, windows, 150)
    peptides = [p for p in _peptides(rng, 60) if len(p) > 8][:24]
    charge = rng.integers(2, 4, len(peptides))
    apex = rng.integers(0, 40, len(peptides))                       # also at the ends of the run
    window = rng.integers(0, 3, len(peptides))
    for p, z, c, w in zip(peptides, charge.tolist(), apex.tolist(), window.tolist()):
        fmz, share, _ = _fragments(p, z)
        for d in range(-5, 6):
            k = (c + d) * 4 + 1 + w
            if 0 <= c + d < 40:
                mz[k] = np.concatenate([mz[k], fmz * (1 + rng.normal(0, 2, fmz.size) * 1e-6)]); intensity[k] = np.concatenate([intensity[k], 5000 * share * np.exp(-0.5 * (d / 1.4) ** 2)])
    for k in range(len(mz)):
        o = np.argsort(mz[k]); mz[k], intensity[k] = mz[k][o], intensity[k][o]
    run = _as_run(rows, off, mz, intensity)
    spectrum = apex * 4 + 1 + window
    reach, sigma, lo, hi, ppm = 4, 1.4, 200.0, 1400.0, 12.0
    masses = ext.build_digest_db(["a"], ["PEPTIDEKAAAAAAR"], 7, 30, 0, 1, False, False, False, 0, True, True).residue_masses()
    table = unmodified(peptides, charge.astype(np.int32), spectrum.astype(np.int32))
    spectra, along, profile = ext.elution_spectra(run, table, masses, ext.FragmentTolerance(ppm, 0.0, 0.0, 0.0), lo, hi, reach, sigma, 3)
    got = spectra.to_dict()
    for i, (p, z) in enumerate(zip(peptides, charge.tolist())):
        ions = np.array(_ions(p, z, lo, hi))
        scans = [spectrum[i] + 4 * d for d in range(-reach, reach + 1)]
        exists = np.array([0 <= s < len(mz) for s in scans])
        y = np.zeros((ions.size, 2 * reach + 1))
        for t, s in enumerate(scans):
            if exists[t]:
                for f, m in enumerate(ions):
                    near = intensity[s][np.abs(mz[s] - m) <= ppm * 1e-6 * m]
                    y[f, t] = np.float32(near.max()) if near.size else 0.0
        centred = np.where(exists, y - y[:, exists].mean(axis=1, keepdims=True), 0.0)
        norm = np.sqrt((centred**2).sum(axis=1))
        s = np.where(exists, np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2), 0.0)
        for step in range(4):
            c = np.where(exists, s - s[exists].mean(), 0.0)
            size = np.sqrt((c**2).sum())
            r = np.where(norm > 0, np.clip(centred @ c / np.maximum(norm * size, 1e-300), 0, 1), 0.0)
            amplitude = np.maximum(0.0, centred @ c / size**2)
            if step < 3:
                s = np.where(r > 0, r**2 / np.maximum(norm, 1e-300), 0.0) @ y
                s = s / s.max()
        o = np.argsort(ions[amplitude > 0], kind="stable")
        a, b = got["offsets"][i], got["offsets"][i + 1]
        np.testing.assert_allclose(got["mz"][a:b], ions[amplitude > 0][o], rtol=1e-9)
        np.testing.assert_allclose(got["intensity"][a:b], amplitude[amplitude > 0][o], rtol=2e-5)
        assert along[i] == pytest.approx((amplitude * r).sum() / amplitude.sum(), rel=1e-5)
        np.testing.assert_allclose(profile[i], s, atol=2e-5)
    assert elution_width(profile) == pytest.approx(1.4, rel=0.2)


@pytest.mark.parametrize("max_missed, oxidation, phospho", [(0, False, False), (2, True, False), (1, True, True)])
def test_groups_hold_one_form_of_every_decoy_for_each_form_of_the_target(max_missed: int, oxidation: bool, phospho: bool) -> None:
    rng = np.random.default_rng(8)
    peptides = _peptides(rng, 250)
    m = 3
    db = ext.build_digest_db(["p"], ["".join(peptides)], 7, 30, max_missed, m, oxidation, phospho, False, 2, True, True)
    # Without displaced decoys a modified form has no complete group: nothing would show that its modification is not there.
    plain = complete_groups(db, m)
    _, pair, rank, _, _, _ = db.peptidoform_summary()
    bare = (db.peptidoform_modifications()[1] == 0).all(axis=1)
    assert len(plain) == 1 and bare[plain[0]].all() and plain[0].size == bare.sum()
    db = ext.build_digest_db(["p"], ["".join(peptides)], 7, 30, max_missed, m, oxidation, phospho, False, 2, True, True, displaced_decoys=True)
    seq, pair, rank, _, mass, _ = db.peptidoform_summary()
    pos, kind = db.peptidoform_modifications()
    fsig = form_signatures(pair, kind)
    groups = complete_groups(db, m)
    assert [g.shape[1] for g in groups] == [m + 1, 2 * m + 1][:1 + (oxidation or phospho)]
    for g in groups:
        np.testing.assert_array_equal(rank[g], np.tile(np.concatenate(([0], np.tile(np.arange(1, m + 1), (g.shape[1] - 1) // m))), (g.shape[0], 1)))
        assert (fsig[g] == fsig[g[:, :1]]).all()
        np.testing.assert_allclose(mass[g[:, :m + 1]], np.repeat(mass[g[:, :1]], m + 1, axis=1), atol=1e-6)
        if g.shape[1] > m + 1:              # the other face: peptide and sites of the target, modification moved by whole teeth of the mass comb
            twin, n_mods = g[:, m + 1:], (kind[g[:, 0]] > 0).sum(axis=1)
            assert (seq[twin] == seq[g[:, :1]]).all() and (pos[twin] == pos[g[:, :1]]).all() and (kind[twin] % 64 == kind[g[:, :1]]).all()
            np.testing.assert_allclose((mass[twin] - mass[g[:, :1]]) / n_mods[:, None], np.tile(1.0005 * np.array([5.0, -5.0, -6.0]), (g.shape[0], 1)), atol=1e-6)
    # What the database tells about some of its forms is what it tells about all of them.
    places = rng.permutation(pair.size)[:200]
    for part, whole in zip(db.peptidoforms_at(places), (seq, pair, rank, db.peptidoform_summary()[3], mass, db.peptidoform_missed(), db.peptidoform_semi(), pos, kind)):
        np.testing.assert_array_equal(part, whole[places])
    signature, missed = db.target_forms()
    np.testing.assert_array_equal(signature, fsig[rank == 0])
    np.testing.assert_array_equal(missed, db.peptidoform_missed()[rank == 0])
    asked = np.unique(np.concatenate([[-5, fsig.max() + 70000], rng.choice(fsig, 40)]))
    for threads in (1, 3):
        np.testing.assert_array_equal(db.places_of(asked, threads), np.flatnonzero(np.isin(fsig, asked)))
    every = np.concatenate([g.ravel() for g in groups])
    assert np.unique(every).size == every.size == pair.size                     # every form once, none left over
    some = np.unique(np.concatenate([fsig[g[::7, 0]] for g in groups]))
    for part, g in zip(complete_groups(db, m, some), groups):
        np.testing.assert_array_equal(part, g[np.isin(fsig[g[:, 0]], some)])
    assert complete_groups(db, m, np.array([-1])) == []


def test_what_the_direct_search_met_is_told_for_every_form_and_charge() -> None:
    rng = np.random.default_rng(6)
    pair, sig, charge = rng.integers(0, 60, 150), rng.choice([0, 1, 257, 2], 150), rng.integers(1, 7, 150)
    won = np.unique((((pair << 16) | sig) << 3) | charge)
    met = {(int(k) >> 19, (int(k) >> 3) & 0xFFFF, int(k) & 7) for k in won}
    form = np.array([(p << 16) | s for p in range(70) for s in (0, 1, 2, 257)])
    at_charge, in_other_form = already_met(won, form)
    for f, here, other in zip(form.tolist(), at_charge.tolist(), in_other_form.tolist()):
        assert here == [(f >> 16, f & 0xFFFF, z) in met for z in range(5)]
        assert other == any(p == f >> 16 and s != f & 0xFFFF for p, s, _ in met)


def _retention_data(rng: np.random.Generator, n: int) -> dict:
    seqs = _peptides(rng, n)
    index = np.asarray(ext.analytical_irts(seqs))
    length = np.array([len(s) for s in seqs])
    acid_first = np.array([s[0] in "DE" for s in seqs])
    # A ridge model cannot express the product; trees can.
    rt = 5 + 40 / (1 + np.exp(-(index - np.median(index)) / 12)) + 4.0 * acid_first * (length > 12) + rng.normal(0, 0.3, n)
    return {"seqs": seqs, "rt": rt, "index": index, "folds": assign_group_folds(sequence_cv_group_ids([s.replace("I", "L") for s in seqs]))}


def _fit(d: dict, rows: np.ndarray | None = None, rt: np.ndarray | None = None, anchors: np.ndarray | None = None):
    n = len(d["seqs"])
    rows = np.arange(n) if rows is None else rows
    none = np.zeros(rows.size, dtype=np.int32)
    keep = np.ones(rows.size, dtype=bool) if anchors is None else anchors
    return fit_rt_model(d["seqs"], rows, (d["rt"] if rt is None else rt)[rows], d["index"][rows], none, none, none + 2, d["folds"][rows], [keep] * 3, 0.0, 60.0, 3)


def test_retention_times_never_rest_on_the_peptide_itself() -> None:
    rng = np.random.default_rng(4)
    d = _retention_data(rng, 3000)
    base, model = _fit(d)
    assert model.valid and all(p.trees.n_trees > 0 for p in model.parts.values())
    assert model.sigma < 0.75
    # Whatever the times of one fold are, what the model says about that fold stays the same.
    fold = d["folds"] == 1
    moved = np.where(fold, rng.uniform(0, 60, fold.size), d["rt"])
    again, _ = _fit(d, rt=moved)
    np.testing.assert_array_equal(again[fold], base[fold])
    assert np.abs(again[~fold] - base[~fold]).max() > 0.01


def test_retention_model_does_not_depend_on_the_order_of_rows_and_resists_wrong_anchors() -> None:
    rng = np.random.default_rng(6)
    d = _retention_data(rng, 3000)
    base, model = _fit(d)
    order = rng.permutation(3000)
    again, _ = _fit(d, rows=order)
    np.testing.assert_allclose(again, base[order], atol=1e-6)
    error = np.median(np.abs(base - d["rt"]))
    # One in a hundred, as at the usual cut, costs little; with one in ten the held-out peptides no longer confirm trees.
    for share, factor in ((0.01, 1.3), (0.1, 2.5)):
        noisy, model = _fit(d, rt=np.where(rng.random(3000) < share, rng.uniform(5, 55, 3000), d["rt"]))
        assert model.valid and np.median(np.abs(noisy - d["rt"])) < factor * error


def test_few_anchors_leave_a_monotone_curve_and_none_leave_no_model() -> None:
    d = _retention_data(np.random.default_rng(7), 600)
    few = np.zeros(600, dtype=bool)
    few[:120] = True
    _, model = _fit(d, anchors=few)
    assert model.valid and all(p.weights is None for p in model.parts.values())
    times, model = _fit(d, anchors=np.zeros(600, dtype=bool))
    assert not model.valid and (times == 30.0).all()


def test_no_trees_are_kept_when_there_is_nothing_to_learn() -> None:
    kept = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x, y = rng.normal(0, 1, (4000, 6)).astype(np.float32), rng.normal(0, 1, 4000)
        kept.append(ext.boost_regression(x, y, np.zeros(4000), (rng.random(4000) < 0.125).astype(np.uint8), 2.5, 2).n_trees)
    assert sum(k > 0 for k in kept) <= 3                    # one block may pass a two-sided 5% test
    x = np.random.default_rng(0).normal(0, 1, (4000, 6)).astype(np.float32)
    learned = ext.boost_regression(x, np.where(x[:, 0] * x[:, 1] > 0, 3.0, -3.0), np.zeros(4000), (np.arange(4000) % 8 == 0).astype(np.uint8), 2.5, 2)
    assert learned.n_trees > 0
    assert np.abs(learned.predict(x, np.zeros(4000), 2) - np.where(x[:, 0] * x[:, 1] > 0, 3.0, -3.0)).mean() < 0.8


def _simulated_run(d: Path, seed: int, oxidized: float = 0.0) -> dict:
    """1,100 of 4,000 peptides elute, each at one charge, in a run with 15 windows of 40 Th. `oxidized`: share of the peptides with
    methionine that elute in an oxidized form as well, half of them together with the unmodified form and half before it."""
    rng = np.random.default_rng(seed)
    peptides = _peptides(rng, 4000)
    present = [peptides[i] for i in np.sort(rng.choice(4000, 1100, replace=False))]
    index = np.asarray(ext.analytical_irts(present))
    z = np.where(rng.random(len(present)) < 0.7, 2, 3)
    n_cycles = 240
    apex = 12 + (n_cycles - 24) * (np.argsort(np.argsort(index)) + 0.5) / index.size + rng.normal(0, 5, index.size)
    amount = np.exp(rng.normal(7.0, 0.9, index.size))
    shown, delta = list(present), [np.zeros(len(p)) for p in present]
    if oxidized > 0:
        both = np.array([i for i, p in enumerate(present) if "M" in p and rng.random() < oxidized])
        for i in both.tolist():
            shown.append(present[i]); delta.append(np.where(np.arange(len(present[i])) == present[i].index("M"), OXIDATION, 0.0))
        apex = np.append(apex, apex[both] - np.where(rng.random(both.size) < 0.5, 0.0, rng.uniform(8, 25, both.size)))
        z, amount = np.append(z, z[both]), np.append(amount, amount[both] * rng.uniform(0.2, 1.0, both.size))
    ions = [_fragments(p, int(c), s) for p, c, s in zip(shown, z, delta)]
    pmz = np.array([i[2] for i in ions])
    windows = [(400.0 + 40.0 * k, 440.0 + 40.0 * k) for k in range(15)]
    run = _Mzml()
    for c in range(n_cycles):
        rt = c * 0.05
        near = np.flatnonzero(np.abs(apex - c) < 7)
        height = amount[near] * np.exp(-0.5 * ((apex[near] - c) / 1.8) ** 2)
        m1, i1 = [rng.uniform(380, 1020, 150)], [rng.exponential(60, 150)]
        for j, a in zip(near.tolist(), height.tolist()):
            m1.append((pmz[j] + np.arange(4) * C13 / z[j]) * (1 + rng.normal(0, 2, 4) * 1e-6)); i1.append(a * 5 * np.array([1.0, 0.7, 0.3, 0.1]))
        run.survey(rt, np.concatenate(m1), np.concatenate(i1))
        for w, (lo, hi) in enumerate(windows):
            mz, inten = [rng.uniform(150, 1800, 120)], [rng.exponential(6, 120)]
            for j, a in zip(near.tolist(), height.tolist()):
                if lo <= pmz[j] < hi and a > 5:
                    fmz, share, _ = ions[j]
                    n = rng.poisson(a * share)
                    mz.append(fmz[n > 0] * (1 + rng.normal(0, 3, int((n > 0).sum())) * 1e-6)); inten.append(n[n > 0] * 10.0)
            run.fragment(rt + 0.001 * (w + 1), 0.5 * (lo + hi), 0, 0.5 * (hi - lo), np.concatenate(mz), np.concatenate(inten))
    inside = ((pmz > 400) & (pmz < 1000)).tolist()
    n = len(present)
    return {"mzml": run.write(d / "dia.mzML"), "fasta": _fasta(d / "db.fasta", peptides), "present": {p for p, k in zip(present, inside) if k}, "dir": d,
            "charge": dict(zip(present, z.tolist())), "oxidized": {p for p, k in zip(shown[n:], inside[n:]) if k}}


@pytest.fixture(scope="module")
def dia(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return _simulated_run(tmp_path_factory.mktemp("dia"), 12)


def _found(result: cupella.CupellaResult, present: set[str]) -> tuple[int, int]:
    p = result.psms
    names = set(p.loc[p["is_target"].astype(bool) & (p["precursor_q"] <= 0.01), "sequence"])
    return len(names & present), len(names - present)


def test_a_run_is_searched_with_the_library_it_makes(dia: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    made: dict = {}
    search = engine._search_dia_pipeline

    def keep(paths, fasta, library, *a, **k):
        made["library"] = library
        return search(paths, fasta, library, *a, **k)

    monkeypatch.setattr(engine, "_search_dia_pipeline", keep)
    result = cupella.search([str(dia["mzml"])], fasta=str(dia["fasta"]), threads=3)
    right, wrong = _found(result, dia["present"])
    assert right > 0.6 * len(dia["present"])
    assert wrong <= 0.03 * right
    info = result.diagnostics["own_library"]
    assert info["n_peptides"] > 300 and info["rt_valid"]
    # Self-predicted decoys: same precursor m/z, charge and pair_id; each member's ions match b/y masses of its own sequence,
    # and its RT and ion shares are predicted symmetrically from its own sequence.
    lib = made["library"]
    start = np.flatnonzero(lib.decoy_rank == 0)
    group = np.arange(lib.n_prec) - np.repeat(start, np.diff(np.append(start, lib.n_prec)))
    assert (np.diff(np.append(start, lib.n_prec)) % 3 == 1).all() and (lib.decoy_rank == np.where(group == 0, 0, (group - 1) % 3 + 1)).all()
    for col in (np.where(lib.displaced, 0.0, lib.precursor_mz), lib.charge, lib.pair_id):
        same = col == np.repeat(col[start], np.diff(np.append(start, lib.n_prec)))
        assert (same | (lib.displaced & (col == 0.0))).all()
    assert np.isfinite(lib.irt).all() and (np.diff(lib.frag_offsets) >= 4).all()
    # Decoys that test the charge: everything of their target but the precursor, which is in another isolation window.
    twin = np.flatnonzero(lib.displaced)
    of = np.searchsorted(start, twin, side="right") - 1
    assert twin.size > 300 and (np.diff(twin.reshape(-1, 3), axis=1) == 1).all()
    assert ((lib.precursor_mz[twin] // 40.0) != (lib.precursor_mz[start[of]] // 40.0)).all()
    for i, t in zip(twin.tolist(), start[of].tolist()):
        assert lib.pep_seq[i] == lib.pep_seq[t] and lib.irt[i] == lib.irt[t]
        np.testing.assert_array_equal(lib.frag_mz[lib.frag_offsets[i]:lib.frag_offsets[i + 1]], lib.frag_mz[lib.frag_offsets[t]:lib.frag_offsets[t + 1]])
    for g in np.random.default_rng(1).choice(start.size, 60, replace=False).tolist():
        for i in range(start[g], start[g] + 4):
            a, b = lib.frag_offsets[i], lib.frag_offsets[i + 1]
            seq = lib.pep_seq[i]
            delta = np.zeros(len(seq))
            text, k = (lib.mod_seq[i] if i == start[g] else lib.mod_seq[i].split("_", 2)[2]), -1
            for ch in text.replace("(UniMod:35)", "*"):
                if ch == "*":
                    delta[k] = OXIDATION
                else:
                    k += 1
            prefix = np.cumsum([MASS[c] for c in seq] + delta)
            table = [((prefix[n - 1] if t == "b" else prefix[-1] - prefix[len(seq) - n - 1] + WATER) + f * PROTON) / f for t in "by" for f in (1, 2) for n in range(1, len(seq))]
            for x in lib.frag_mz[a:b]:
                assert min(abs(m - x) for m in table) < 1e-4, (lib.mod_seq[i], x)
            assert float(lib.frag_int[a:b].max()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("windows, everywhere", [
    ([(400.0 + 25.0 * k, 426.0 + 25.0 * k) for k in range(32)], True),                       # guard bands of 1 Th
    ([(396.4 + 4.0 * k, 404.4 + 4.0 * k) for k in range(151)], True),                        # staggered by half
    ([(350.0, 387.0), (386.0, 416.0), (415.0, 439.0), (438.0, 470.0), (469.0, 520.0), (519.0, 600.0), (599.0, 720.0), (719.0, 955.0), (954.0, 1650.0)], False),
    ([(400.0, 1000.0)], False),
])
def test_a_precursor_that_tests_a_charge_is_where_the_peptide_is_not(windows: list[tuple[float, float]], everywhere: bool) -> None:
    from cupella.own_library import other_windows
    rng = np.random.default_rng(4)
    w = np.array(windows)
    z = rng.integers(2, 5, 3000)
    mz = rng.uniform(700.0, 3500.0, z.size) / z + PROTON
    z, mz = z[(mz > w.min()) & (mz < w.max())], mz[(mz > w.min()) & (mz < w.max())]
    at = other_windows(mz, z, w[rng.permutation(len(w))], 3)
    teeth = (at - mz[:, None]) * z[:, None] / 1.0005
    np.testing.assert_allclose(teeth, np.rint(teeth), atol=1e-6)
    assert (np.abs(teeth) > 0.5).all() and all(np.unique(np.rint(t)).size == 3 for t in teeth)

    def together(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.array([((w[:, 0] <= min(x, y)) & (max(x, y) < w[:, 1])).any() for x, y in zip(a, b)])

    apart = np.ones(at.shape, dtype=bool)
    for k in range(3):
        for other in range(1, 5):
            apart[:, k] &= ~together(np.where(z == other, mz, (mz - PROTON) * z / other + PROTON), at[:, k])
    near = np.abs(np.rint(teeth))
    assert (apart | (near >= 5)).all() and (apart.all() if everywhere else apart.any() or len(w) == 1)
    assert all(((w[:, 0] <= x) & (x < w[:, 1])).any() for x in at.ravel())          # each place is one that the run measures
    if len(w) == 1:
        far = near.max(axis=1)
        middle = np.minimum(mz - w.min(), w.max() - mz) * z > 7.1
        assert (far[middle] == 6).all() and (far[~middle] >= 6).all() and far.max() == 7


def test_a_charge_state_that_is_not_there_is_not_called(dia: dict) -> None:
    """Every peptide of the run has one charge. That it is there does not make it be there at another one."""
    result = cupella.search([str(dia["mzml"])], fasta=str(dia["fasta"]), threads=3)
    p = result.psms[result.psms["is_target"].astype(bool) & (result.psms["precursor_q"] <= 0.01)]
    known = p[p["sequence"].isin(dia["present"])]
    other = int((known["charge"].to_numpy() != np.array([dia["charge"][s] for s in known["sequence"]])).sum())
    assert len(known) > 500 and other <= 0.01 * len(known)


def test_oxidized_forms_are_called_where_they_are_and_not_beside_every_peptide(tmp_path: Path) -> None:
    """In windows of 40 Th an oxidized form that is not there shares its unmodified fragments with the peptide that is."""
    run = _simulated_run(tmp_path, 5, oxidized=0.6)
    result = cupella.search([str(run["mzml"])], fasta=str(run["fasta"]), threads=3)
    p = result.psms[result.psms["is_target"].astype(bool) & (result.psms["precursor_q"] <= 0.01)]
    called = set(p.loc[p["mod_sequence"].astype(str).str.contains("UniMod:35", regex=False), "sequence"])
    assert len(run["oxidized"]) > 100 and len(called & run["oxidized"]) > 0.7 * len(run["oxidized"])
    assert len(called - run["oxidized"]) <= 0.02 * len(called)
    # A modified form of a peptide that was met has decoys with its peptide and another modification; of others nothing is known.
    lib = result.own_library
    start = np.flatnonzero(lib.decoy_rank == 0)
    size = np.diff(np.append(start, lib.n_prec))
    modified = (lib.stratum[start] & 0xFFFFFF) > 0
    away = np.abs(lib.precursor_mz - np.repeat(lib.precursor_mz[start], size)) * lib.charge
    tested = np.add.reduceat(lib.displaced & (away < 7), start)
    there = np.array([lib.pep_seq[i] in run["present"] for i in start.tolist()])
    assert set(tested[modified]) == {0, 3} and not tested[~modified].any()
    assert (tested[modified & there] > 0).mean() > 0.8 and (tested[modified & ~there] > 0).mean() < 0.5


def test_the_route_does_not_depend_on_threads_or_on_the_order_of_the_fasta_file(dia: dict) -> None:
    base = cupella.search([str(dia["mzml"])], fasta=str(dia["fasta"]), threads=1).psms
    entries = [">" + e for e in dia["fasta"].read_text().split(">")[1:]]
    other = dia["dir"] / "reordered.fasta"
    other.write_text("".join(entries[i] for i in np.random.default_rng(2).permutation(len(entries))))
    again = cupella.search([str(dia["mzml"])], fasta=str(other), threads=4).psms
    key = ["sequence", "charge", "decoy_rank"] if "decoy_rank" in base else ["sequence", "charge"]
    a, b = (x.sort_values(key + ["rt_apex"]).reset_index(drop=True) for x in (base, again))
    assert len(a) == len(b)
    pd.testing.assert_frame_equal(a[["sequence", "charge", "rt_apex", "score", "precursor_q", "protein_q"]], b[["sequence", "charge", "rt_apex", "score", "precursor_q", "protein_q"]], rtol=1e-6, atol=1e-6)


def _direct_search(rng: np.random.Generator, name: str, forms: np.ndarray) -> engine._DirectSearch:
    """A run that has found some peptide forms; the intensities of a spectrum tell its form and its run."""
    n = forms.size
    mz = np.sort(rng.uniform(200.0, 1500.0, (n, 5)), axis=1)
    spectra = ext.from_arrays(
        np.arange(n + 1, dtype=np.int64) * 5, mz.ravel(), np.repeat(1000.0 * forms + sum(map(ord, name)), 5).astype(np.float32), np.arange(n, dtype=np.int32), np.full(n, 2, dtype=np.uint8),
        np.zeros(n, dtype=np.float32), np.zeros(n), np.zeros(n), np.zeros(n), np.full(n, 2, dtype=np.int32),
    )
    found = pd.DataFrame({"key": forms, "score": rng.normal(0.0, 1.0, n), "rt_min": 10.0 + 0.05 * forms, "mobility": np.nan}).iloc[spectra.to_dict()["scan_num"]].reset_index(drop=True)
    nothing = np.zeros(0)
    return engine._DirectSearch((name,), (0.0, 100.0), np.zeros((0, 2)), {}, nothing, nothing, nothing, nothing, found[["key", "rt_min", "mobility"]].copy(), found, spectra)


def test_every_form_teaches_with_its_best_spectrum_whatever_the_order_of_the_runs() -> None:
    def runs() -> list[engine._DirectSearch]:
        rng = np.random.default_rng(3)
        return [_direct_search(rng, name, np.sort(rng.choice(1000, 300, replace=False))) for name in "abcd"]

    seen = []
    for order in ((0, 1, 2, 3), (3, 1, 0, 2)):
        teachers, best = engine._Teachers(), {}
        for r in (x := runs()):
            for row in r.found.itertuples():
                if row.key not in best or row.score > best[row.key][0]:
                    best[row.key] = row.score, 1000.0 * row.key + ord(r.fingerprint[0])
        for k in order:
            teachers.add(x[k])
            assert x[k].found is None and x[k].spectra is None
        assert teachers.found["key"].is_unique and set(teachers.found["key"]) == set(best)
        held = teachers.spectra.to_dict()
        for i, row in enumerate(teachers.found.itertuples()):
            assert (row.score, float(held["intensity"][held["offsets"][i]])) == best[row.key]
            assert held["offsets"][i + 1] - held["offsets"][i] == 5
        seen.append(teachers.found.sort_values("key")[["key", "score", "run"]].reset_index(drop=True))
    pd.testing.assert_frame_equal(*seen)


def test_times_of_several_runs_meet_on_one_scale() -> None:
    rng = np.random.default_rng(4)
    runs = [_direct_search(rng, name, np.sort(rng.choice(1000, size, replace=False))) for name, size in (("a", 500), ("b", 300), ("c", 12))]
    runs[1].times["rt_min"] = 1.1 * runs[1].times["rt_min"] - 2.0
    keys = np.arange(1000)
    got = engine._common_times(runs, keys)
    known = np.isin(keys, runs[0].times["key"]) | np.isin(keys, runs[1].times["key"])
    np.testing.assert_allclose(got[known], 10.0 + 0.05 * keys[known], atol=0.3)
    assert np.isnan(got[~known]).all()                      # the third run shares too few forms with the first to tell the time


def test_a_union_of_sorted_lists() -> None:
    rng = np.random.default_rng(5)
    parts = [np.unique(rng.integers(0, 5000, n)) for n in (10, 0, 4000, 1, 300, 700)]
    np.testing.assert_array_equal(engine._union(parts), np.unique(np.concatenate(parts)))


def test_a_run_without_peptides_gives_no_calls(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    run = _Mzml()
    for c in range(40):
        run.survey(c * 0.05, rng.uniform(400, 1000, 300), rng.exponential(100, 300))
        for w in range(8):
            run.fragment(c * 0.05 + 0.001 * (w + 1), 425.0 + 50 * w, 0, 25.0, rng.uniform(150, 1600, 400), rng.exponential(100, 400))
    result = cupella.search([str(run.write(tmp_path / "noise.mzML"))], fasta=str(_fasta(tmp_path / "db.fasta", _peptides(rng, 500))), threads=2)
    assert len(result.psms) == 0 or not (result.psms["is_target"].astype(bool) & (result.psms["precursor_q"] <= 0.01)).any()



def test_rt_conv_gradients_and_invariances() -> None:
    g_raw = np.random.default_rng(0).normal(0, 1, 16).astype(np.float32)
    max_abs, _, n_checked = ext._rt_conv_grad_check("ACDEFGHIKLMNPQRSTVWY", g_raw, 5e-4)
    assert n_checked > 400 and max_abs < 6e-4
    rng = np.random.default_rng(11)
    seqs = _peptides(rng, 1600)
    x = rng.normal(0, 1, (1600, 8)).astype(np.float32)
    held = (np.arange(1600) % 8 == 0).astype(np.uint8)
    # Pure noise: rejected cleanly
    noise_m = ext.fit_rt_conv(seqs, x, rng.normal(0, 4, 1600), np.zeros(1600), held, None, None, 8, 3)
    assert not noise_m.valid or noise_m.loss_best < noise_m.loss_start
    # Sequence motif signal: bit-exact 1t == 4t, row-order invariant, and predict == predict_indexed
    y = np.array([3.5 * ("W" in s[:4] or "F" in s[:4]) - 3.0 * ("P" in s[2:-2]) + 0.25 * len(s) for s in seqs]) + rng.normal(0, 0.2, 1600)
    m1 = ext.fit_rt_conv(seqs, x, y, np.zeros(1600), held, None, None, 10, 1)
    m4 = ext.fit_rt_conv(seqs, x, y, np.zeros(1600), held, None, None, 10, 4)
    assert m4.valid
    p1 = m1.predict(seqs, x, np.zeros(1600), None, None, 1)
    p4 = m4.predict(seqs, x, np.zeros(1600), None, None, 4)
    np.testing.assert_array_equal(p1, p4)
    perm = rng.permutation(1600)
    mp = ext.fit_rt_conv([seqs[i] for i in perm], x[perm], y[perm], np.zeros(1600), held[perm], None, None, 10, 3)
    np.testing.assert_array_equal(p4, mp.predict(seqs, x, np.zeros(1600), None, None, 3))
    inv = np.repeat(np.arange(800, dtype=np.int64), 2)
    x2 = rng.normal(0, 1, (1600, 8)).astype(np.float32)
    s2 = rng.normal(10, 2, 1600)
    p_direct = m4.predict([seqs[i] for i in inv.tolist()], x2, s2, None, None, 3)
    p_idx = m4.predict_indexed(seqs[:800], inv, x2, s2, 3)
    np.testing.assert_allclose(p_idx, p_direct, rtol=1e-6, atol=1e-6)



def test_sharded_and_nontryptic_dia_from_fasta(dia: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Forced multi-shard semi-tryptic DIA from FASTA matches unsharded recovery with low unrelated false calls."""
    unsharded = cupella.search([str(dia["mzml"])], fasta=str(dia["fasta"]), enzyme="semi-tryptic", threads=3)
    monkeypatch.setattr(engine, "_DDA_SHARD_OCC_THRESHOLD", 10)
    monkeypatch.setattr(engine, "_DDA_SHARD_TARGET_OCC", 15_000.0)
    sharded = cupella.search([str(dia["mzml"])], fasta=str(dia["fasta"]), enzyme="semi-tryptic", threads=3)
    r_un, _ = _found(unsharded, dia["present"])
    r_sh, _ = _found(sharded, dia["present"])
    assert r_sh > 0.7 * len(dia["present"])
    assert abs(r_un - r_sh) <= 34               # at 1% error one decoy more or less moves the list by 100 / 3 targets
    p = sharded.psms
    called = set(p.loc[p["is_target"].astype(bool) & (p["precursor_q"] <= 0.01), "sequence"])
    # Exclude semi-tryptic substrings or missed-cleavage junctions touching a planted peptide
    unrelated = [w for w in called - dia["present"] if not any(w in pr or pr in w or pr[:6] in w or pr[-6:] in w for pr in dia["present"])]
    assert len(unrelated) <= 0.03 * r_sh


def test_hla_and_phospho_dia_from_fasta_alone(tmp_path: Path) -> None:
    """FASTA-only DIA discovers non-tryptic HLA-I 9..11-mers (where trypsin finds 0) and localizes phosphosites with pAla."""
    rng = np.random.default_rng(21)
    letters = [c for c in MASS if c not in "KR"]
    # Build 60 proteins without K/R around planted HLA-I 9..11-mer peptides ending in L/V/Y/F
    prots = ["".join(rng.choice(letters, size=90)) for _ in range(60)]
    hla_present: set[str] = set()
    phos_present: set[tuple[str, int]] = set()
    items: list[tuple[str, int, np.ndarray | None]] = []
    for k in range(65):
        p_idx = k % len(prots)
        L = int(rng.integers(9, 12))
        st = 10 + (k // len(prots)) * 15
        body = list(prots[p_idx][st:st + L])
        body[-1] = str(rng.choice(["L", "V", "Y", "F"]))
        if k < 25:
            # Make it a phosphorylated peptide with one true pS/pT and an Ala decoy site!
            body[2] = "A"
            site = 5
            body[site] = "S"
            seq = "".join(body)
            prots[p_idx] = prots[p_idx][:st] + seq + prots[p_idx][st + L:]
            delta = np.zeros(L)
            delta[site] = 79.96633089
            items.append((seq, 2, delta))
            phos_present.add((seq, site))
        else:
            seq = "".join(body)
            prots[p_idx] = prots[p_idx][:st] + seq + prots[p_idx][st + L:]
            items.append((seq, 2, None))
        hla_present.add(seq)
    fa = tmp_path / "hla.fasta"
    fa.write_text("".join(f">sp|H{i:04d}|H{i:04d}\n{s}\n" for i, s in enumerate(prots)))
    windows = [(380.0 + 40.0 * w, 420.0 + 40.0 * w) for w in range(12)]
    n_cycles = 120
    apex = np.linspace(12, n_cycles - 12, len(items))
    run = _Mzml()
    keep_hla: set[str] = set()
    keep_phos: set[tuple[str, int]] = set()
    for seq, z, delta in items:
        _, _, pmz = _fragments(seq, z, delta)
        if 380.0 < pmz < 860.0:
            keep_hla.add(seq)
            if delta is not None:
                keep_phos.add((seq, 5))
    for c in range(n_cycles):
        rt = c * 0.05
        m1, i1 = [rng.uniform(370, 880, 90)], [rng.exponential(40, 90)]
        for j, (seq, z, delta) in enumerate(items):
            if abs(apex[j] - c) < 6:
                _, _, pmz = _fragments(seq, z, delta)
                h = 900.0 * np.exp(-0.5 * ((apex[j] - c) / 1.7) ** 2)
                m1.append((pmz + np.arange(4) * C13 / z) * (1 + rng.normal(0, 2, 4) * 1e-6))
                i1.append(h * 6 * np.array([1.0, 0.65, 0.25, 0.08]))
        run.survey(rt, np.concatenate(m1), np.concatenate(i1))
        for w, (lo, hi) in enumerate(windows):
            mz, inten = [rng.uniform(150, 1600, 70)], [rng.exponential(4, 70)]
            for j, (seq, z, delta) in enumerate(items):
                if abs(apex[j] - c) < 6:
                    fmz, share, pmz = _fragments(seq, z, delta)
                    if lo <= pmz < hi:
                        h = 900.0 * np.exp(-0.5 * ((apex[j] - c) / 1.7) ** 2)
                        n = rng.poisson(h * share)
                        mz.append(fmz[n > 0] * (1 + rng.normal(0, 3, int((n > 0).sum())) * 1e-6))
                        inten.append(n[n > 0] * 10.0)
            run.fragment(rt + 0.001 * (w + 1), 0.5 * (lo + hi), 0, 0.5 * (hi - lo), np.concatenate(mz), np.concatenate(inten))
    mzml = run.write(tmp_path / "hla_dia.mzML")
    tryp = cupella.search([str(mzml)], fasta=str(fa), enzyme="trypsin", modifications=["Oxidation@M", "Phospho@STY", "pAla"], threads=3)
    assert _found(tryp, keep_hla)[0] == 0
    hla = cupella.search([str(mzml)], fasta=str(fa), enzyme="nonspecific", modifications=["Oxidation@M", "Phospho@STY", "pAla"], threads=3)
    right, _ = _found(hla, keep_hla)
    assert right >= 0.60 * len(keep_hla)
    sites = hla.ptm_sites
    conf_sites = sites[sites["global_flr"] <= 0.05] if len(sites) else sites
    assert len(conf_sites) >= 0.5 * len(keep_phos)
    assert not conf_sites["is_pala_decoy"].astype(bool).any()
    assert (conf_sites["localized_sites_1based"].astype(str) == "[6]").mean() >= 0.85



def test_mixed_fold_anchor_counts_share_one_log_bayes_factor_scale() -> None:
    """Regression test: folds with different positive/negative sample counts (or straddling the HGB/IRLS threshold)
    must share one sample-prior-free log-Bayes-factor scale with zero cross-fold shift."""
    rng = np.random.default_rng(7)
    n_pairs, m = 6000, 3
    n = n_pairs * (m + 1)
    pair_id = np.repeat(np.arange(n_pairs, dtype=np.int32), m + 1)
    dr = np.tile(np.arange(m + 1, dtype=np.int32), n_pairs)
    is_t = dr == 0
    gid = np.arange(n_pairs, dtype=np.uint64)
    folds = assign_group_folds(gid, n_folds=3)
    true_pair = np.zeros(n_pairs, dtype=bool)
    true_pair[:1500] = True
    real_row = is_t & true_pair[pair_id]
    fnames = list(ext.dia_packed_feature_names())
    signs = rng.choice([-1.0, 1.0], size=int(real_row.sum()))
    irt = np.linspace(0, 60, n_pairs)
    rt_apex = np.repeat(irt, m + 1) + rng.normal(0, 0.3, n)
    rt_feats = np.zeros((n_pairs, 12), dtype=np.float32)
    rm0 = engine._fit_dia_rt_model(irt[:200], irt[:200], 0.0, 60.0, rt_feats[:200])

    for n_strong, min_found in ((299, 1450), (75, 900)):
        rng_i = np.random.default_rng(7)
        strong_init = np.zeros(n_pairs, dtype=bool)
        strong_init[:n_strong] = True
        x_base = rng_i.normal(0, 1, (n, len(fnames))).astype(np.float32)
        x_base[is_t & strong_init[pair_id], 0] += 4.0
        x_base[real_row, 1] = signs * 3.0 + rng_i.normal(0, 0.2, int(real_row.sum()))
        x_base[real_row, 2] = signs * 3.0 + rng_i.normal(0, 0.2, int(real_row.sum()))
        chosen, sc, _, _ = engine._dia_group_cv_rescore_and_pick(
            x_base, np.zeros(n, dtype=np.float32), fnames, np.zeros(n, dtype=bool),
            x_base[:, 0].astype(np.float64), is_t, pair_id, np.arange(n, dtype=np.int64), np.zeros(n, dtype=np.int32),
            rt_apex, np.full(n, 4.0, dtype=np.float32), irt, rt_feats, (0.0, 60.0), rm0, 4.0, m, 3, n_folds=3, cv_group_id=gid,
        )
        q, win = engine._fast_mk_qvalues(sc, is_t[chosen], pair_id[chosen], m, n_pairs)
        ok = win & is_t[chosen] & (q <= 0.01)
        assert int((ok & true_pair[pair_id[chosen]]).sum()) >= min_found
        assert int((ok & ~true_pair[pair_id[chosen]]).sum()) <= max(5, int(0.02 * int(ok.sum())))
        meds = [float(np.median(sc[folds[pair_id[chosen]] == k])) for k in range(3)]
        assert max(meds) - min(meds) < 0.35



def test_direct_evidence_seeds_rescoring_when_raw_rank_score_has_few_anchors() -> None:
    """Regression test: when raw 1D base_score yields < 30 Pass-2 seed positives in a noisy wide-window run
    (as on TripleTOF SWATH), out-of-fold DirectEvidence (`more[:, 0]`) seeds rescoring without leaking on pure noise."""
    rng = np.random.default_rng(19)
    n_pairs, m = 4000, 3
    n = n_pairs * (m + 1)
    pair_id = np.repeat(np.arange(n_pairs, dtype=np.int32), m + 1)
    dr = np.tile(np.arange(m + 1, dtype=np.int32), n_pairs)
    is_t = dr == 0
    gid = np.arange(n_pairs, dtype=np.uint64)
    true_pair = np.zeros(n_pairs, dtype=bool)
    true_pair[:800] = True
    real_row = is_t & true_pair[pair_id]
    fnames = list(ext.dia_packed_feature_names())
    x_base = rng.normal(0, 1, (n, len(fnames))).astype(np.float32)
    # Noisy raw base_score: < 15 anchors at 5% FDR alone, but strong multi-feature + DirectEvidence separation!
    x_base[real_row, 0] += 0.6
    x_base[real_row, 1] += 2.2
    x_base[real_row, 2] += 2.2
    more_sig = rng.normal(0, 1, (n, 4)).astype(np.float32)
    more_sig[real_row, 0] += 4.2
    irt = np.linspace(0, 60, n_pairs)
    rt_apex = np.repeat(irt, m + 1) + rng.normal(0, 0.3, n)
    rt_feats = np.zeros((n_pairs, 12), dtype=np.float32)
    rm0 = engine._fit_dia_rt_model(irt[:200], irt[:200], 0.0, 60.0, rt_feats[:200])

    # Without DirectEvidence (`more=None`), raw base_score starves (< 30 seed positives -> fallback)
    _, _, _, diag_no = engine._dia_group_cv_rescore_and_pick(
        x_base, np.zeros(n, dtype=np.float32), fnames, np.zeros(n, dtype=bool),
        x_base[:, 0].astype(np.float64), is_t, pair_id, np.arange(n, dtype=np.int64), np.zeros(n, dtype=np.int32),
        rt_apex, np.full(n, 4.0, dtype=np.float32), irt, rt_feats, (0.0, 60.0), rm0, 4.0, m, 3, n_folds=3, cv_group_id=gid, more=None,
    )
    assert not diag_no["used_rescoring"]

    # With DirectEvidence (`more=more_sig`), rescoring activates cleanly and recovers > 90% of true pairs
    chosen, sc, _, diag_yes = engine._dia_group_cv_rescore_and_pick(
        x_base, np.zeros(n, dtype=np.float32), fnames, np.zeros(n, dtype=bool),
        x_base[:, 0].astype(np.float64), is_t, pair_id, np.arange(n, dtype=np.int64), np.zeros(n, dtype=np.int32),
        rt_apex, np.full(n, 4.0, dtype=np.float32), irt, rt_feats, (0.0, 60.0), rm0, 4.0, m, 3, n_folds=3, cv_group_id=gid, more=more_sig,
    )
    assert diag_yes["used_rescoring"]
    q, win = engine._fast_mk_qvalues(sc, is_t[chosen], pair_id[chosen], m, n_pairs)
    ok = win & is_t[chosen] & (q <= 0.01)
    assert int((ok & true_pair[pair_id[chosen]]).sum()) >= 720
    assert int((ok & ~true_pair[pair_id[chosen]]).sum()) <= max(4, int(0.02 * int(ok.sum())))

    # Pure noise DirectEvidence: returns 0 false calls
    x_null = rng.normal(0, 1, (n, len(fnames))).astype(np.float32)
    more_null = rng.normal(0, 1, (n, 4)).astype(np.float32)
    ch_n, sc_n, _, _ = engine._dia_group_cv_rescore_and_pick(
        x_null, np.zeros(n, dtype=np.float32), fnames, np.zeros(n, dtype=bool),
        x_null[:, 0].astype(np.float64), is_t, pair_id, np.arange(n, dtype=np.int64), np.zeros(n, dtype=np.int32),
        rt_apex, np.full(n, 4.0, dtype=np.float32), irt, rt_feats, (0.0, 60.0), rm0, 4.0, m, 3, n_folds=3, cv_group_id=gid, more=more_null,
    )
    qn, wn = engine._fast_mk_qvalues(sc_n, is_t[ch_n], pair_id[ch_n], m, n_pairs)
    assert int((wn & is_t[ch_n] & (qn <= 0.01)).sum()) == 0

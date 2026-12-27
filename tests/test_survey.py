"""Precursors in the survey scans of data-dependent runs: how much there is of each, and those that a run holds without having picked them."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cupella
from cupella import _cupella_ext as ext
from cupella.engine import _fit_smooth_monotone_curve
from cupella.runs import Minutes
from cupella.survey import Precursors, Survey, groups_seen, look_for_missing

from test_mixture import C13, PROTON, _Mzml, _fasta, _fragments, _peptides

SIGMA, CYCLE = 0.12, 0.03


def _envelope(mass: np.ndarray) -> np.ndarray:
    """Shares of M to M+3 of average peptides, M first."""
    units = mass / 111.1254
    one, two = units * 0.0596, units * 0.0048
    return np.column_stack([np.ones(mass.size), one, one ** 2 / 2 + two, one ** 3 / 6 + one * two])


def _resolved(m: np.ndarray, y: np.ndarray, ppm: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """As on any instrument two peaks that are closer than it can resolve are one: here, the stronger."""
    order = np.argsort(m)
    m, y = m[order], y[order]
    keep, step = np.ones(m.size, dtype=bool), 1
    while step < m.size and (close := m[step:] - m[:-step] < 1e-6 * ppm * m[step:]).any():
        keep[:-step] &= ~(close & (y[step:] > y[:-step]))
        keep[step:] &= ~(close & (y[:-step] >= y[step:]))
        step += 1
    return m[keep], y[keep]


def _survey_scans(rng: np.random.Generator, mz: np.ndarray, z: np.ndarray, minute: np.ndarray, height: np.ndarray, length: float, noise: int = 150, ppm: float = 1.5, shift: float = 0.0) -> tuple[np.ndarray, list, list]:
    """Survey scans in which precursors elute in Gaussian peaks; `height`: of M + M+1."""
    times, share = np.arange(0.0, length, CYCLE), _envelope((mz - PROTON) * z)
    share = share / share[:, :2].sum(axis=1, keepdims=True)
    m, y = [], []
    for t in times:
        k = np.flatnonzero(np.abs(minute - t) < 4 * SIGMA)
        i = height[k, None] * np.exp(-0.5 * ((t - minute[k, None]) / SIGMA) ** 2) * share[k] * rng.lognormal(0.0, 0.05, (k.size, 4))
        at = (mz[k, None] + np.arange(4) * C13 / z[k, None]) * (1 + 1e-6 * rng.normal(shift, ppm, (k.size, 4)))
        seen = i > 20.0
        a, b = _resolved(np.concatenate([at[seen], rng.uniform(350, 1300, noise)]), np.concatenate([i[seen], 20.0 + rng.exponential(60.0, noise)]))
        m.append(a); y.append(b)
    return times, m, y


def _as_run(times: np.ndarray, mz: list, intensity: list):
    order = [np.argsort(m) for m in mz]
    n = len(mz)
    return ext.from_arrays(
        np.concatenate([[0], np.cumsum([m.size for m in mz])]).astype(np.int64), np.concatenate([m[o] for m, o in zip(mz, order)]), np.concatenate([i[o] for i, o in zip(intensity, order)]).astype(np.float32),
        np.arange(1, n + 1, dtype=np.int32), np.ones(n, dtype=np.uint8), times.astype(np.float32), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, dtype=np.int32),
    )


def _some(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    z = rng.integers(2, 4, n)
    return (rng.uniform(900, 2400, n) + 0.05 * rng.random(n)) / z + PROTON, z.astype(np.int32)


def _which(mz: np.ndarray, z: np.ndarray) -> Precursors:
    return Precursors(mz, z, np.full(mz.size, np.nan, dtype=np.float32))


def test_minute_amount_and_width_of_known_peaks() -> None:
    rng = np.random.default_rng(1)
    mz, z = _some(rng, 400)
    minute, height = rng.uniform(1.0, 29.0, 400), np.exp(rng.uniform(6.0, 12.0, 400))
    scans = _survey_scans(rng, mz, z, minute, height, 30.0, shift=0.8)
    run = _as_run(*scans)
    survey = Survey(run, 0.0, 25.0, 2)
    picked = minute + rng.normal(0.0, SIGMA, 400)           # a spectrum is taken somewhere on the peak
    survey.learn(_which(mz, z), picked)
    assert survey.width == pytest.approx(SIGMA, rel=0.1)
    assert abs(survey.shift - 0.8) < 0.15 and survey.tol > 2.5       # the ions scatter by 1.5 ppm about 0.8 ppm
    apex, amount, error = survey.at(_which(mz, z), picked)
    assert np.median(np.abs(apex - minute)) < CYCLE and np.mean(np.abs(apex - minute) < SIGMA) > 0.95
    assert np.median(np.abs(np.log2(amount / height))) < 0.12 and np.median(np.abs(error)) < 1.0
    # neither threads nor the order of the questions matter
    order = rng.permutation(400)
    again = Survey(run, survey.shift, survey.tol, 5, survey.width).at(_which(mz[order], z[order]), picked[order])
    for a, b in zip((apex, amount, error), again):
        np.testing.assert_array_equal(a[order], b)
    # amounts scale with the signal
    brighter = Survey(_as_run(scans[0], scans[1], [8.0 * i for i in scans[2]]), survey.shift, survey.tol, 2, survey.width).at(_which(mz, z), picked)
    np.testing.assert_allclose(brighter[1], 8.0 * amount, rtol=1e-6)


@pytest.mark.parametrize("spread", [0.5, 1.5])
def test_the_tolerance_ends_where_chance_begins(spread: float) -> None:
    """In a full scan an ion hides what is near it, so that beyond its own scatter other peaks are rarer about it than elsewhere: there the tolerance ends."""
    rng = np.random.default_rng(4)
    mz, z = _some(rng, 600)
    minute, height = rng.uniform(1.0, 9.0, 600), np.exp(rng.uniform(6.0, 9.0, 600))
    survey = Survey(_as_run(*_survey_scans(rng, mz, z, minute, height, 10.0, noise=40_000, ppm=spread)), 0.0, 25.0, 1)
    survey.learn(_which(mz, z), minute)
    assert 1.5 * spread < survey.tol < 12.0
    assert np.median(np.abs(np.log2(survey.at(_which(mz, z), minute)[1] / height))) < 0.2


def test_known_precursors_that_the_survey_scans_do_not_show_teach_nothing() -> None:
    """Half of the known precursors leave nothing in the survey scans: the weaker half has no mass error to learn from."""
    rng = np.random.default_rng(9)
    mz, z = _some(rng, 80)
    there = np.arange(80) < 38
    minute = rng.uniform(1.0, 9.0, 80)
    survey = Survey(_as_run(*_survey_scans(rng, mz[there], z[there], minute[there], np.full(38, 5e4), 10.0, noise=0)), 0.0, 25.0, 1)
    survey.learn(_which(mz, z), minute)
    assert survey.tol == 25.0 and survey.width == pytest.approx(SIGMA, rel=0.1)


def test_a_spectrum_taken_far_down_a_tail_leads_to_the_top() -> None:
    rng = np.random.default_rng(5)
    mz, z = _some(rng, 60)
    first, share, times, m, y = rng.uniform(2.0, 26.0, 60), _envelope((mz - PROTON) * z), np.arange(0.0, 30.0, CYCLE), [], []
    for now in times:
        late = now - first
        i = 50_000.0 * np.where(late < 0.0, np.exp(-0.5 * (late / SIGMA) ** 2), np.exp(-late / 0.6))[:, None] * share
        m.append((mz[:, None] + np.arange(4) * C13 / z[:, None])[i > 20.0]); y.append(i[i > 20.0])
    survey = Survey(_as_run(times, m, y), 0.0, 5.0, 1, SIGMA)
    near, far = survey.at(_which(mz, z), first + 0.1), survey.at(_which(mz, z), first + 15 * SIGMA)
    np.testing.assert_array_equal(near[0], far[0])
    np.testing.assert_array_equal(near[1], far[1])
    assert np.abs(near[0] - first).max() < SIGMA


def test_a_precursor_without_a_peak_has_no_amount() -> None:
    rng = np.random.default_rng(2)
    mz, z = _some(rng, 50)
    run = _as_run(*_survey_scans(rng, mz, z, np.full(50, 5.0), np.full(50, 5000.0), 30.0, noise=0))
    survey = Survey(run, 0.0, 7.5, 1, SIGMA)
    apex, amount, _ = survey.at(_which(mz, z), np.full(50, 20.0))
    assert (amount == 0.0).all() and (apex == 20.0).all()
    empty = Survey(ext.from_arrays(np.array([0, 1]), np.array([500.0]), np.array([1.0], dtype=np.float32), np.array([1], dtype=np.int32), np.array([2], dtype=np.uint8), np.array([1.0], dtype=np.float32), np.array([500.0]), np.array([499.0]), np.array([501.0]), np.array([2], dtype=np.int32)), 0.0, 25.0, 1)
    empty.learn(_which(mz, z), np.full(50, 20.0))
    assert empty.width == 0.0 and (empty.at(_which(mz, z), np.full(50, 20.0))[1] == 0.0).all()


def _experiment(seed: int, n: int = 2400, runs: int = 3, picked: float = 0.6, absent_in_last: float = 0.4):
    """Precursors that elute in every run, but for a share that the last run lacks; each run has picked some of them. Every run has a clock of its own."""
    rng = np.random.default_rng(seed)
    mz, z = _some(rng, n)
    base, height = rng.uniform(2.0, 38.0, n), np.exp(rng.normal(8.5, 1.2, n))
    there = np.ones((n, runs), dtype=bool)
    there[rng.random(n) < absent_in_last, -1] = False
    own = there & (rng.random((n, runs)) < picked)
    minute, error, surveys = np.full((n, runs), np.nan), np.zeros((n, runs)), []
    for r in range(runs):
        at = base + 0.5 * r + 0.8 * np.sin(base / 12.0 + r) + rng.normal(0.0, 0.03, n)
        run = _as_run(*_survey_scans(rng, mz[there[:, r]], z[there[:, r]], at[there[:, r]], height[there[:, r]] * rng.lognormal(0.0, 0.2, int(there[:, r].sum())), 42.0))
        survey = Survey(run, 0.0, 7.5, 2, SIGMA)
        k = np.flatnonzero(own[:, r])
        minute[k, r], amount, error[k, r] = survey.at(_which(mz[k], z[k]), at[k] + rng.normal(0.0, 0.5 * SIGMA, k.size))
        own[k[amount <= 0.0], r] = False
        surveys.append(survey)
    minute[~own] = np.nan
    known = [np.flatnonzero(own[:, r]) for r in range(runs)]
    table = Minutes(n, [(k, minute[k, r], np.ones(k.size)) for r, k in enumerate(known)])
    table.align([np.zeros(k.size) for k in known], lambda x, y, r: _fit_smooth_monotone_curve(x, y, 0.0, 42.0), [CYCLE / 12 ** 0.5] * runs)
    return mz, z, there, own, minute, error, table, surveys


def test_what_a_run_did_not_pick_is_found_and_what_it_lacks_is_not() -> None:
    mz, z, there, own, minute, error, table, surveys = _experiment(7)
    fold = np.arange(mz.size) % 3
    for r, survey in enumerate(surveys):
        found = look_for_missing(r, table, survey, _which(mz, z), own, minute[:, r], error, fold, 0.01, 2)
        assert found is not None and not own[found.precursor, r].any() and (found.q <= 0.01).all() and (found.amount > 0.0).all()
        known = own[:, np.arange(3) != r].any(axis=1) & ~own[:, r]
        right = there[found.precursor, r]
        assert right.sum() > 0.8 * (known & there[:, r]).sum()
        assert (~right).sum() <= 0.03 * found.precursor.size
        assert np.isfinite(found.score[found.precursor, 0]).all() and not np.isfinite(found.score[own[:, r]]).any()
        same = look_for_missing(r, table, Survey(survey.run, 0.0, 7.5, 4, SIGMA), _which(mz, z), own, minute[:, r], error, fold, 0.01, 4)
        np.testing.assert_array_equal(found.precursor, same.precursor); np.testing.assert_array_equal(found.q, same.q)


def test_a_run_with_nothing_of_what_the_others_know_gets_nothing() -> None:
    mz, z, there, own, minute, error, table, surveys = _experiment(8, absent_in_last=0.85)
    found = look_for_missing(2, table, surveys[2], _which(mz, z), own, minute[:, 2], error, np.arange(mz.size) % 3, 0.01, 2)
    wrong = 0 if found is None else int((~there[found.precursor, 2]).sum())
    assert wrong <= 0.01 * (~there[:, 2]).sum()


def test_survey_scans_without_any_of_the_known_masses_give_nothing() -> None:
    """As in a run whose survey scans lie: no peak near any precursor or any of its copies."""
    mz, z, _, own, minute, error, table, _ = _experiment(9, n=900)
    lying = Survey(_as_run(np.arange(0.0, 42.0, CYCLE), [np.array([3000.0])] * 1400, [np.array([1.0])] * 1400), 0.0, 7.5, 1, SIGMA)
    assert look_for_missing(2, table, lying, _which(mz, z), own, minute[:, 2], error, np.arange(mz.size) % 3, 0.01, 1) is None


def test_protein_groups_seen_count_the_copies() -> None:
    rng = np.random.default_rng(3)
    group = np.repeat(np.arange(1000), 3)
    ratio = rng.normal(0.0, 1.0, (3000, 4))
    ratio[: 900, 0] += 8.0                                  # 300 groups are there
    ratio[rng.random((3000, 4)) < 0.3] = -np.inf
    seen = groups_seen(ratio, group, 1000, 0.01)
    assert seen[:300].mean() > 0.9 and seen[300:].sum() <= 6
    assert not groups_seen(ratio, np.full(3000, -1), 1000, 0.01).any()
    assert groups_seen(rng.normal(0.0, 1.0, (3000, 4)), group, 1000, 0.01).sum() <= 3


@pytest.fixture(scope="module")
def three_runs(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Three runs of one sample; each fragments half of the peptides that elute. The last one lacks a sixth of them."""
    d = tmp_path_factory.mktemp("survey")
    rng = np.random.default_rng(11)
    peptides = _peptides(rng, 1800)
    present = [peptides[i] for i in np.sort(rng.choice(1800, 900, replace=False))]
    z = np.where(rng.random(900) < 0.75, 2, 3).astype(np.int32)
    mz = np.array([_fragments(p, int(c))[2] for p, c in zip(present, z)])
    base, height = rng.uniform(2.0, 38.0, 900), np.exp(rng.normal(9.5, 1.0, 900))
    lacks = np.zeros((900, 3), dtype=bool)
    lacks[:150, 2] = True
    picked = ~lacks & (rng.random((900, 3)) < 0.5)
    files = []
    for r in range(3):
        k = np.flatnonzero(~lacks[:, r])
        at = base + 0.4 * r + rng.normal(0.0, 0.02, 900)
        times, m, y = _survey_scans(rng, mz[k], z[k], at[k], height[k] * 2.0 ** r, 41.0)
        run = _Mzml()
        for t, a, b in zip(times, m, y):
            run.survey(float(t), a, b)
        for i in np.flatnonzero(picked[:, r]):
            fmz, share, _ = _fragments(present[i], int(z[i]))
            n = rng.multinomial(160, share)
            ions = np.concatenate([rng.uniform(150, 1800, 60), fmz[n > 0] * (1 + rng.normal(0, 3, int((n > 0).sum())) * 1e-6)])
            run.fragment(float(at[i] + rng.normal(0.0, 0.5 * SIGMA)), float(mz[i]), int(z[i]), 0.7, ions, np.concatenate([rng.exponential(1.2, 60), n[n > 0] * 10.0]))
        run.spectra.sort(key=lambda s: s[1])
        files.append(str(run.write(d / f"run{r}.mzML")))
    result = cupella.search(files, fasta=str(_fasta(d / "db.fasta", peptides)), threads=2)
    return {"dir": d, "files": files, "present": present, "z": z, "lacks": lacks, "picked": picked, "height": height, "peptides": peptides, "result": result}


def _table(world: dict, result: cupella.CupellaResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """By peptide present and run: identified by a spectrum, found in the survey scans, and the amount."""
    number = {(p, int(c)): i for i, (p, c) in enumerate(zip(world["present"], world["z"]))}
    by, found, amount = np.zeros((900, 3), dtype=bool), np.zeros((900, 3), dtype=bool), np.full((900, 3), np.nan)
    for row in result.precursors.itertuples():
        i = number.get((row.sequence, row.charge))
        if i is None:
            continue
        r = int(row.run_id[-1])
        (by if row.by_spectrum else found)[i, r] = True
        amount[i, r] = row.amount
    return by, found, amount


def test_search_fills_the_runs_from_their_survey_scans(three_runs) -> None:
    result = three_runs["result"]
    by, found, amount = _table(three_runs, result)
    assert not (by & found).any() and not result.precursors.duplicated(["run_id", "sequence", "charge", "mod_pos0", "mod_type0", "mod_pos1", "mod_type1"]).any()
    known = by.any(axis=1)[:, None] & ~by
    assert by.sum() > 0.85 * three_runs["picked"].sum()
    assert found.sum() > 0.8 * (known & ~three_runs["lacks"]).sum()
    assert (found & three_runs["lacks"]).sum() <= 3
    # each run holds twice as much as the one before
    both = np.isfinite(amount[:, 0]) & np.isfinite(amount[:, 1])
    assert np.median(np.log2(amount[both, 1] / amount[both, 0])) == pytest.approx(1.0, abs=0.05)
    assert np.median(np.abs(np.log2(amount[:, 0] / three_runs["height"]))[np.isfinite(amount[:, 0])]) < 0.15
    # proteins are compared after what whole runs differ in is taken off, and more of them have a value in every run
    matrix = result.protein_matrix[["run0", "run1", "run2"]]
    assert (matrix.max(axis=1) - matrix.min(axis=1)).median() < 0.2
    gone = {f"sp|P{i // 5:05d}|P{i // 5:05d}" for i, p in enumerate(three_runs["peptides"]) if p in set(np.array(three_runs["present"])[three_runs["lacks"][:, 2]])}
    kept = {f"sp|P{i // 5:05d}|P{i // 5:05d}" for i, p in enumerate(three_runs["peptides"]) if p in set(np.array(three_runs["present"])[~three_runs["lacks"][:, 2]])}
    assert matrix.loc[matrix.index.isin(kept)].notna().all(axis=1).mean() > 0.97
    assert matrix.loc[matrix.index.isin(gone - kept), "run2"].notna().sum() <= 1
    assert set(result.diagnostics["across_runs"]) >= {"run0", "run1", "run2", "aligned_pairs"}


def test_a_single_run_keeps_its_own_precursors(three_runs) -> None:
    result = cupella.search(three_runs["files"][:1], fasta=str(three_runs["dir"] / "db.fasta"), threads=2)
    assert result.precursors["by_spectrum"].all() and (result.precursors["amount"] > 0.0).mean() > 0.98
    confident = result.psms[result.psms["is_target"] & (result.psms["spectrum_q"] <= 0.01)]
    assert len(result.precursors) == len(confident.drop_duplicates(["sequence", "charge", "mod_pos0", "mod_type0", "mod_pos1", "mod_type1"]))


def test_the_order_and_the_names_of_the_runs_do_not_matter(three_runs) -> None:
    files = [Path(three_runs["files"][i]) for i in (2, 0, 1)]
    other = cupella.search([str(f) for f in files], fasta=str(three_runs["dir"] / "db.fasta"), threads=3)
    keys = ["run_id", "sequence", "charge", "mod_pos0", "mod_type0"]
    a, b = (x.precursors.sort_values(keys).reset_index(drop=True)[[*keys, "minute", "amount", "q", "by_spectrum"]] for x in (three_runs["result"], other))
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_precursors_are_written(three_runs, tmp_path: Path) -> None:
    three_runs["result"].write(tmp_path)
    assert len(pd.read_csv(tmp_path / "precursors.tsv", sep="\t")) == len(three_runs["result"].precursors)

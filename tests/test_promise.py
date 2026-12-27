"""Which candidates of a library search are worth keeping: the gate in the kernel against plain Python, and what must not depend on it."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from test_per_run_q import _build_synthetic_library, _render_dia_run

import cupella
from cupella import _cupella_ext as ext
from cupella import engine
from cupella.evidence import learn_promise, least_worth, look_of
from cupella.fdr import infer_protein_groups
from cupella.prior import MatchOdds, SearchSpace

_LOOK = np.array([look_of(c) for c in ext.dia_packed_feature_names()])
_MASS = {"A": 71.03711, "D": 115.02694, "E": 129.04259, "F": 147.06841, "G": 57.02146, "H": 137.05891, "L": 113.08406, "N": 114.04293,
         "S": 87.03203, "T": 101.04768, "V": 99.06841, "W": 186.07931, "Y": 163.06333, "K": 128.09496}
_WATER, _PROTON, _C13 = 18.010565, 1.007276, 1.003355


def _window(seed: int, n: int = 600, cycles: int = 160):
    """A run with one isolation window full of chance peaks, and `n` peptides that are looked for in it, every third of which is there
    at a known cycle."""
    rng = np.random.default_rng(seed)
    text = ["".join(rng.choice([a for a in _MASS if a != "K"], 10)) + "K" for _ in range(n)]
    tail = np.array([np.cumsum([_MASS[a] for a in t[::-1]]) for t in text])
    precursor = (tail[:, -1] + _WATER + 2 * _PROTON) / 2.0
    fragment = tail[:, 3:9] + _WATER + _PROTON
    strength = rng.exponential(1.0, fragment.shape) + 0.2
    strength /= strength.max(axis=1, keepdims=True)
    middle, there = rng.integers(10, cycles - 10, n), np.arange(n) % 9 < 3          # some in every fold of the test
    spectra, minute, level = [], [], []
    for c in range(cycles):
        elution = np.where(there, 3000.0 * np.exp(-0.5 * ((c - middle) / 1.5) ** 2), 0.0)
        on = elution > 30.0
        survey = [np.concatenate((precursor[on], precursor[on] + _C13 / 2.0, rng.uniform(400.0, 1000.0, 200))),
                  np.concatenate((elution[on], 0.6 * elution[on], rng.exponential(200.0, 200)))]
        series = [np.concatenate((fragment[on].ravel(), rng.uniform(200.0, 1200.0, 6000))),
                  np.concatenate(((elution[on, None] * strength[on] * rng.lognormal(0.0, 0.2, (int(on.sum()), 6))).ravel(), rng.exponential(200.0, 6000)))]
        for k, (mz, height) in enumerate((survey, series)):
            order = np.argsort(mz)
            spectra.append((mz[order] * (1.0 + rng.normal(0.0, 3e-6, mz.size)), height[order]))
            minute.append(0.05 * c + 0.02 * k)
            level.append(1 + k)
    for k, (mz, height) in enumerate(spectra):
        order = np.argsort(mz)
        spectra[k] = mz[order], height[order]
    scans, level = np.arange(2 * cycles, dtype=np.int32), np.array(level, dtype=np.uint8)
    centre = np.where(level == 2, 700.0, 0.0)
    run = ext.from_arrays(np.cumsum([0] + [mz.size for mz, _ in spectra]), np.concatenate([mz for mz, _ in spectra]), np.concatenate([h for _, h in spectra]).astype(np.float32),
                          scans, level, np.array(minute, dtype=np.float32), centre, centre - 350.0, centre + 350.0, scans * 0)
    index = ext.build_dia_run_index(run, scans[::2], [scans[1::2]], [np.zeros(cycles, dtype=np.int8)], 1)
    order = np.argsort(-strength, axis=1)

    def extract(promise, n_threads: int = 1, nnls: bool = False):
        return ext.score_dia_all_strips_packed(
            index, np.array([0, n], dtype=np.int64), np.arange(n, dtype=np.int32), precursor, np.full(n, 2, dtype=np.int32), np.zeros(n, dtype=np.float32), np.full(n, 99.0, dtype=np.float32),
            np.arange(n + 1, dtype=np.int64) * 6, np.take_along_axis(fragment, order, axis=1).ravel(), np.take_along_axis(strength, order, axis=1).ravel().astype(np.float32),
            15.0, 0.0, 15.0, 0.0, 1.5, 4, n_threads, 0.25, np.arange(n, dtype=np.int32) // 4, "".join(text).encode(), np.arange(n + 1, dtype=np.int32) * 11, np.ones(n, dtype=np.uint8), nnls,
            np.empty(0, dtype=np.float32), 0.0, 3, 3.0, 3.0, promise=promise)

    return extract, middle, there


def test_the_gate_keeps_what_its_judges_promise_and_nothing_else() -> None:
    extract, middle, there = _window(1)
    full = extract(None)
    who, x, none = full["prec_idx"], full["X_base"], np.zeros((full["prec_idx"].size, 0), dtype=np.float32)
    at_home = there[who] & (np.abs(full["rt_apex"] / 0.05 - middle[who]) < 2.0)
    fold = who % 3
    promise = learn_promise(x, _LOOK, np.flatnonzero(at_home), np.flatnonzero(~at_home), fold, (np.arange(there.size) % 3).astype(np.uint8), 0.02, 1)
    z = np.empty((3, who.size))
    for f in range(3):
        rows = np.flatnonzero(fold == f).astype(np.int32)
        z[:, rows] = promise.start[f] + np.cumsum([part.score(x, none, rows, 1) for part in promise.looks[f]], axis=0)
    margin = (z - np.array(promise.least)[fold].T).min(axis=0)
    keep = margin >= 0.0
    assert np.abs(margin[np.abs(margin) > 0.0]).min() > 1e-9
    assert 0.05 * who.size < keep.sum() < 0.6 * who.size and np.mean(keep[at_home]) > 0.9
    assert all(np.any((z[k] < np.array(promise.least)[fold, k]) & (z[:k] >= np.array(promise.least)[fold, :k].T).all(axis=0)) for k in range(3))      # every look gives some up
    for n_threads in (1, 3):
        got = extract(promise, n_threads)
        # the candidate that defines a bar may fall on either side of it by rounding
        sure = np.isin(4 * got["prec_idx"] + got["peak_rank"], 4 * who[margin == 0.0] + full["peak_rank"][margin == 0.0], invert=True)
        want = margin > 0.0
        for c in ("prec_idx", "peak_rank", "apex_scan_idx", "xic_area", "ms1_area"):
            assert np.array_equal(got[c][sure], full[c][want]), c
        assert np.array_equal(got["X_base"][sure][:, _LOOK < 3], x[want][:, _LOOK < 3])
        np.testing.assert_allclose(got["rank_score"][sure], full["rank_score"][want], rtol=0.0, atol=1e-9)


def test_what_is_given_up_holds_few_right_ones() -> None:
    rng = np.random.default_rng(3)
    right = np.arange(200_000) < 6_000
    s = np.where(right, rng.normal(3.0, 2.0, right.size), rng.normal(-3.0, 2.0, right.size))
    ratio = 1.5 * s                                     # of the two normal laws
    bars = [least_worth(ratio, ratio, 6_000, up) for up in (1e-4, 1e-3, 1e-2, 1e-1)]
    lost = [float(np.mean(ratio[right] < b)) for b in bars]
    assert bars == sorted(bars)
    for up, share in zip((1e-3, 1e-2, 1e-1), lost[1:]):
        assert 0.4 * up < share < 2.0 * up
    assert lost[0] < 1e-3
    assert least_worth(ratio, ratio, 6_000, 0.0) == ratio.min()


def _standing(score: np.ndarray, is_t: np.ndarray, peptide: np.ndarray, space: SearchSpace) -> np.ndarray:
    """How a run says that its peaks are right, before their proteins are asked."""
    odds = MatchOdds(score, is_t, peptide, space, 3, True, 2)
    return odds(score, peptide) - odds.log_odds[peptide] + odds.at_large


def test_runs_meet_on_one_scale_whatever_their_scores_and_what_was_given_up() -> None:
    rng = np.random.default_rng(5)
    n = 12_000
    peptide, is_t = np.repeat(np.arange(n), 4), np.tile(np.arange(4) == 0, n)
    space = SearchSpace.complete(np.arange(n + 1), np.arange(n) // 10, n // 10)
    there = is_t & (rng.random(n) < 0.3)[peptide]
    score = rng.normal(0.0, 1.0, peptide.size) + 4.0 * there
    whole = _standing(score, is_t, peptide, space)
    assert np.abs(_standing(5.0 * score + 7.0, is_t, peptide, space) - whole).max() < 1e-6
    for bar in (0.0, 1.0):
        keep = score > bar
        near = np.abs(whole[keep]) < 4.0                    # where it is decided what is called
        assert near.sum() > 500 and np.median(np.abs(_standing(score[keep], is_t[keep], peptide[keep], space) - whole[keep])[near]) < 0.4
    right = np.mean(there[is_t & (whole > 1.0) & (whole < 3.0)])        # and they are what they say
    assert 0.7 < right < 0.97


def test_protein_groups_do_not_depend_on_what_was_given_up() -> None:
    """Long and short proteins of which few are there, and right peptides that often score no better than chance ones."""
    n_prot, bars = 6_000, (-1.0, 0.0, 2.0)
    names = [f"P{i:05d}" for i in range(n_prot)]
    whole, few, blind = 0, np.zeros(len(bars)), 0
    for seed in (12, 13, 14):
        rng = np.random.default_rng(seed)
        per = rng.integers(3, 60, n_prot)
        offset, of = np.arange(int(per.sum()) + 1), np.repeat(np.arange(n_prot), per)
        there = rng.random(of.size) < np.where(np.arange(n_prot) < 600, rng.beta(1.0, 4.0, n_prot), 0.0)[of]
        pep, rank = np.repeat(np.arange(of.size), 4), np.tile(np.arange(4), of.size)
        score = rng.normal(-3.0, 2.0, pep.size)
        score[(rank == 0) & there[pep]] += 5.0

        def called(bar: float, complete: bool) -> int:
            k = score > bar
            g = infer_protein_groups(score[k], rank[k], pep[k], offset, of, names, 3, 2, complete=complete).table
            assert not complete or g["n_razor_peptides"].max() == per.max()
            return int((g["is_target"] & (g["protein_q"] <= 0.02)).sum())

        whole += called(-np.inf, False)
        few += [called(bar, True) for bar in bars]
        blind += called(bars[-1], False)
    assert np.abs(few - whole).max() <= 0.02 * whole
    assert blind < 0.85 * whole


@pytest.mark.parametrize("why", ["it has no peaks", "it has only chance peaks", "no candidate is worth keeping"])
def test_a_run_of_which_nothing_is_left(why: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blank injections: alone, and beside a run with peptides, which must not notice it."""
    library, peptides = _build_synthetic_library(tmp_path, n_prots=80, peps_per_prot=3, seed=201)
    full, blank = tmp_path / "full.mzML", tmp_path / "blank.mzML"
    _render_dia_run(full, peptides[:150], seed=202)
    if why != "no candidate is worth keeping":
        _render_dia_run(blank, [], seed=203, n_bg_peaks=0 if why == "it has no peaks" else 1500)
    else:
        _render_dia_run(blank, peptides[:150], seed=203, n_bg_peaks=1500)          # decoys need chance candidates to be learned from
        learn, seen = engine.learn_promise, []

        def nothing(*args, **kwargs):
            seen.append(learn(*args, **kwargs))
            return ext.Promise(seen[-1].looks, seen[-1].start, [[math.inf] * 3] * len(seen[-1].start), args[5])

        monkeypatch.setattr(engine, "learn_promise", nothing)
    result = cupella.search(blank, library=library, threads=2)
    assert why != "no candidate is worth keeping" or len(seen) == 1
    assert result.diagnostics["nan_count"] == 0 and result.diagnostics["inf_count"] == 0
    assert len(result.psms) == 0 or why == "it has only chance peaks" and not (result.psms["precursor_q"] <= 0.05).any()
    assert not result.protein_matrix.notna().to_numpy().any()
    if why != "no candidate is worth keeping":
        both = cupella.search([full, blank], library=library, threads=2)
        calls = both.psms[both.psms["is_target"] & (both.psms["run_precursor_q"] <= 0.01)]
        assert len(calls) >= 60 and set(calls["run_id"]) == {"full"}
        assert both.diagnostics["nan_count"] == 0 and both.diagnostics["inf_count"] == 0

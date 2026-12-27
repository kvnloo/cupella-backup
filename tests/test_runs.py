"""Runs that vouch for each other: exact arithmetic of the prior, a second look that finds more, and false transfers that stay counted."""
from __future__ import annotations

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella import engine, twin
from cupella.fdr import multi_knockoff_qvalues
from cupella.prior import ScoreRatio
from cupella.runs import Look, OtherRuns, look_again

M, COLUMNS, REACH, SPAN = 3, 5, 0.1, (0.0, 120.0)


class Experiment:
    """Precursors that are real or not, real ones in each run with a chance of their own. A right peak elutes at one time, chance peaks lie anywhere within 5 min.
    Entry pair * (M + 1) + rank; every run has its own clock. A look at a run is the best of the peaks within a window."""

    def __init__(self, seed: int, n: int = 6000, runs: int = 4, real: float = 0.4, gap: float = 3.0, absent_run: bool = False, order: tuple[int, ...] | None = None) -> None:
        rng = np.random.default_rng(seed)
        self.n, self.runs = n, runs
        self.real = rng.random(n) < real
        tendency = np.where(self.real, 1.0 / (1.0 + np.exp(-rng.normal(1.0, 2.0, n))), 0.0)
        self.there = rng.random((n, runs)) < tendency[:, None]
        if absent_run:
            self.there[: n // 2, -1] = False            # half of the precursors belong to an organism that is not in the last run
        apex, peaks = rng.uniform(10.0, 90.0, n), 7
        self.entry = np.repeat(np.arange(n * (M + 1)), peaks)
        first = np.arange(self.entry.size) % peaks == 0
        self.seen = []
        for r in range(runs):
            right = first & (self.entry % (M + 1) == 0) & self.there[self.entry // (M + 1), r]
            x = rng.normal(0.0, 1.0, (self.entry.size, COLUMNS)) + (gap / np.sqrt(COLUMNS)) * right[:, None]
            minute = apex[self.entry // (M + 1)] + np.where(right, 0.02 * rng.standard_t(4, self.entry.size), rng.uniform(-5.0, 5.0, self.entry.size))
            self.seen.append((x.astype(np.float32), minute * (1.0 + 0.01 * r) + 0.3 * r))
        order = tuple(range(runs)) if order is None else order
        self.there, self.seen = self.there[:, order], [self.seen[r] for r in order]
        self.pair_of, self.rank = np.repeat(np.arange(n), M + 1).astype(np.int32), np.tile(np.arange(M + 1), n)

    def look(self, r: int, asked: np.ndarray, minute: np.ndarray, spread: np.ndarray, *_: np.ndarray) -> dict[str, np.ndarray]:
        x, at = self.seen[r]
        lo, hi = np.full(self.rank.size, np.inf), np.full(self.rank.size, -np.inf)
        lo[asked], hi[asked] = minute - 5.0 * spread - REACH, minute + 5.0 * spread + REACH
        k = np.flatnonzero((at >= lo[self.entry]) & (at <= hi[self.entry]))
        score = x[k].sum(axis=1).astype(np.float64)
        k, score = (v[np.lexsort((-score, self.entry[k]))] for v in (k, score))
        e = self.entry[k]
        start = np.maximum.accumulate(np.where(np.concatenate([[True], e[1:] != e[:-1]]), np.arange(e.size), 0)) if e.size else np.zeros(0, dtype=np.int64)
        return {"prec_idx": e.astype(np.int32), "peak_rank": (np.arange(e.size) - start).astype(np.int32), "rank_score": score.astype(np.float32), "rt_apex": at[k].astype(np.float32), "X_base": x[k]}

    def q_in_run(self, score: np.ndarray, entry: np.ndarray) -> np.ndarray:
        return multi_knockoff_qvalues(score, self.rank[entry] == 0, self.pair_of[entry], M)[0]

    def search(self, n_threads: int = 2, blank: int | None = None) -> tuple[np.ndarray, np.ndarray, list]:
        """Precursors called in every run by the first look alone and by both, and what the second look returned."""
        first, alone, rows = [], np.zeros((self.n, self.runs), dtype=bool), []
        everything = np.arange(self.rank.size)
        for r in range(self.runs):
            h = self.look(r, everything, np.zeros(self.rank.size), np.full(self.rank.size, 100.0))
            best = np.flatnonzero(h["peak_rank"] == 0)
            if blank == r:
                best = best[:0]
            e, s = h["prec_idx"][best].astype(np.int64), h["rank_score"][best].astype(np.float64)
            ratio = ScoreRatio(s, self.rank[e] == 0, np.full(e.size, -1.0), M, True)(s) if e.size else s
            first.append((e, ratio, h["rt_apex"][best].astype(np.float64)))
            q = self.q_in_run(ratio, e)
            alone[self.pair_of[e[(self.rank[e] == 0) & (q <= 0.01)]], r] = True
            t = np.flatnonzero(self.rank[e] == 0)
            rows.append(Look(self.pair_of[e[t]], first[-1][2][t], ratio[t], lambda n=t.size: np.ones((n, 6)), lambda p: np.full(p.size, -1.0), np.packbits(np.ones(self.n, dtype=bool))))
        others = OtherRuns(rows, self.n, n_threads)
        q = [self.q_in_run(l + others.prior_of(self.pair_of[e], r), e)[self.rank[e] == 0] for r, (e, l, _) in enumerate(first)]
        others.align(q, lambda x, y, r: engine._fit_smooth_monotone_curve(x, y, *SPAN), [0.005] * self.runs)
        both, again = np.zeros_like(alone), []
        for r, (e, l, minute) in enumerate(first):
            a = look_again(r, others, e, l, minute, self.pair_of, self.rank, None, np.arange(self.n), REACH, M, 0.01, self.q_in_run, self.look, n_threads)
            hit = (self.rank[a.entry] == 0) & (a.q <= 0.01)
            both[self.pair_of[a.entry[hit]], r] = True
            again.append(a)
        return alone, both, again


def _prior(protein: np.ndarray, ratio: np.ndarray, searched: np.ndarray, n_threads: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of every precursor (row) in every run (column), and the grid of effects with its law."""
    prior = ext.RunsPrior(protein.shape[0])
    for r in range(protein.shape[1]):
        prior.add(protein[:, r], ratio[:, r], searched[:, r], n_threads)
    prior.learn(n_threads)
    return np.column_stack([prior.log_odds(protein[:, r], ratio[:, r], searched[:, r], n_threads) for r in range(protein.shape[1])]), prior.effect, prior.law


def test_prior_from_other_runs_equals_the_plain_reference() -> None:
    rng = np.random.default_rng(1)
    for seed in range(6):
        n, runs = 60, 2 + seed % 3
        protein, ratio = rng.normal(-2.0, 3.0, (n, runs)), np.where(rng.random((n, runs)) < 0.5, rng.normal(4.0, 2.0, (n, runs)), rng.normal(-3.0, 1.0, (n, runs)))
        ratio[rng.random((n, runs)) < 0.1] = -np.inf
        searched = (rng.random((n, runs)) < 0.9).astype(np.uint8)
        got, effect, law = _prior(protein, ratio, searched, 1 + seed % 3)
        want, want_effect, want_law = twin.ref_runs_prior(protein.tolist(), ratio.tolist(), searched.tolist())
        np.testing.assert_allclose(effect, want_effect, atol=1e-12)
        np.testing.assert_allclose(law, want_law, rtol=1e-4, atol=1e-7)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_the_own_evidence_of_a_run_stays_out_of_its_prior() -> None:
    """Some precursors are seen in every run and some in none. More evidence in one run raises the others, not itself."""
    rng = np.random.default_rng(2)
    shape = (600, 3)
    protein, searched = np.full(shape, -1.0), np.ones(shape, dtype=np.uint8)
    ratio = np.where(np.arange(600)[:, None] < 300, rng.normal(8.0, 1.0, shape), rng.normal(-4.0, 1.0, shape))
    before = _prior(protein, ratio, searched)[0]
    assert before[:300].min() > before[300:].max() + 2.0
    ratio[400, 1] = 30.0
    after = _prior(protein, ratio, searched)[0]
    assert abs(after[400, 1] - before[400, 1]) < 0.2                  # only through the law, which one precursor hardly moves
    assert (after[400, [0, 2]] > before[400, [0, 2]] + 1.0).all()


def test_every_run_gains_and_false_transfers_stay_counted() -> None:
    alone, joined, false, called = 0, 0, 0, 0
    for seed in range(4):
        x = Experiment(seed, absent_run=True)
        before, after, _ = x.search()
        alone, joined = alone + (before & x.there).sum(), joined + (after & x.there).sum()
        false, called = false + (after & ~x.there).sum(), called + after.sum()
        half = x.n // 2
        lost = np.flatnonzero(x.real[:half] & x.there[:half, :-1].any(axis=1))         # real, seen in other runs, and never in the last one
        assert after[lost, -1].mean() < 0.02
    assert joined > 1.3 * alone
    assert false / called < 0.0125, (false, called)


def test_absent_precursors_win_like_their_decoys_however_often_they_are_seen_elsewhere() -> None:
    targets = decoys = 0
    for seed in range(6):
        x = Experiment(seed, real=1.0, absent_run=True)
        a = x.search()[2][-1]
        score = a.own + a.prior
        _, won = multi_knockoff_qvalues(score, x.rank[a.entry] == 0, x.pair_of[a.entry], M)
        cut = np.quantile(score[won & (x.rank[a.entry] == 0) & x.there[x.pair_of[a.entry], -1]], 0.02)
        absent = won & (score >= cut) & ~x.there[x.pair_of[a.entry], -1]
        targets, decoys = targets + (absent & (x.rank[a.entry] == 0)).sum(), decoys + (absent & (x.rank[a.entry] > 0)).sum()
    expected = (targets + decoys) / (M + 1)
    assert targets + decoys > 400
    assert abs(targets - expected) < 4 * np.sqrt(expected), (targets, decoys)


def test_order_of_runs_and_threads_do_not_matter() -> None:
    order = (2, 0, 3, 1)
    a, b, c = Experiment(5, n=3000).search(1)[1], Experiment(5, n=3000).search(5)[1], Experiment(5, n=3000, order=order).search(3)[1]
    assert np.array_equal(a, b) and np.array_equal(a[:, order], c)


def test_a_run_that_shows_nothing_gets_only_what_the_second_look_finds() -> None:
    x = Experiment(6, n=3000)
    alone, both, again = x.search(blank=1)
    assert not alone[:, 1].any() and not both[:, 1].any()            # without a peak to align by no minute is known
    assert again[1].entry.size == 0 and not again[1].hits
    assert (both[:, [0, 2, 3]] & x.there[:, [0, 2, 3]]).sum() > 1.2 * (alone[:, [0, 2, 3]] & x.there[:, [0, 2, 3]]).sum()


def test_what_the_first_look_is_sure_of_stays() -> None:
    x = Experiment(7, n=3000)
    _, _, again = x.search()
    for r, a in enumerate(again):
        assert np.isfinite(a.own).all() and np.isfinite(a.prior).all() and ((a.q >= 0.0) & (a.q <= 1.0)).all()
        assert np.unique(a.entry).size == a.entry.size
        assert (a.hits["prec_idx"][a.hit[a.hit >= 0]] == a.entry[a.hit >= 0]).all()


def test_malformed_tables_are_refused() -> None:
    ok, yes = np.zeros(3), np.ones(3, dtype=np.uint8)
    for args in ((np.zeros(2), ok, yes), (ok, np.zeros(4), yes), (np.full(3, np.nan), ok, yes), (ok, np.full(3, np.inf), yes), (ok, np.full(3, np.nan), yes)):
        with pytest.raises(ValueError):
            ext.RunsPrior(3).add(*args)

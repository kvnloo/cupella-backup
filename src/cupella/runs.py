"""What the runs of an experiment say about each other, and the second look at every run that follows from it.

A precursor that a run has missed may be known from the others: that it is real, how readily it is seen, when it elutes and with which
pattern of fragments. So every run is read once more and asked for these precursors alone, each only near the minute at which it should
elute there. A target and its decoys are looked for at the same minute, with the same pattern and the same prior, all three taken from
the target in the OTHER runs. A precursor that is absent from this run has only chance peaks there, the target's no better than its
decoys', so counting decoys gives the share of false transfers. What the second look adds to the first has an error rate of its own.

An error with a real cause, such as a relative that shares most fragments, repeats in every run at the same time, and the decoys do
not repeat it. The list of a run can therefore not tell whether a precursor is real. It counts only together with the
experiment-wide list, where a target and each of its decoys bring their own evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import _cupella_ext as ext
from .evidence import Judge
from .prior import ScoreRatio

_SURE, _LIKELY = 0.01, 0.05     # share of wrong peaks among those that align two runs; the second when fewer than _MEET of the first kind meet
_MEET = 40
_NEAREST = 8                    # so many runs, those with the most peaks in common, tell a run when to look
_KNOWN = 0.02                   # least chance that the expected minute is right for which a precursor is looked for
_VOUCHED = 0.9, 0.99            # chance, by the other runs, that a precursor is there and that its minute is right, with which it teaches the first judge
_ROUNDS = 3                     # of teaching a judge
_FEW = 25                       # right or chance peaks that are too few to learn from
_LOST = 1e-5                    # share of the right peaks that may go as hopeless when a run is done
_REACH = 40.0                   # log ratios are cut here


def _chance(log_odds: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(log_odds, -700.0, 700.0)))


@dataclass
class Expected:
    """What the other runs say about precursors in one run (one row each): when they should elute there, how far off that may be, and the chance that it is right."""
    minute: np.ndarray
    spread: np.ndarray
    known: np.ndarray


@dataclass
class Look:
    """What the first look at one run has shown. `pair`: those whose target has a peak there, in rising order; `minute`: of the peak; `ratio`: its log likelihood ratio of right
    against chance; `areas()`: of its fragments. `protein(pair)`: log odds of a precursor in this run from the other peptides of its proteins. `searched`: which pairs the windows
    of the run hold, as packed bits."""
    pair: np.ndarray
    minute: np.ndarray
    ratio: np.ndarray
    areas: Callable[[], np.ndarray]
    protein: Callable[[np.ndarray], np.ndarray]
    searched: np.ndarray
    at_large: float | None = None
    calibrated: bool = True


class Minutes:
    """When `n` precursors elute in the runs of an experiment. `peaks`: for every run the rows of the precursors with a peak there, in rising order, the minute of the best one,
    and the chance that it is right."""

    def __init__(self, n: int, peaks: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
        self.n, self.peaks = n, peaks
        self.clocks: list[list[tuple[int, tuple[np.ndarray, np.ndarray], float]]] = [[] for _ in peaks]      # by run: other runs, the curve from their minutes, its spread
        self.info: dict[str, Any] = {}

    def align(self, q: list[np.ndarray], fit: Callable[[np.ndarray, np.ndarray, int], tuple[np.ndarray, np.ndarray]], finest: list[float]) -> None:
        """Curves from the minutes of one run to those of another, through the peaks that are sure in both. `q`: of the peaks of every run; `finest`: how well a run can
        tell an apex at best."""
        n_runs = len(self.peaks)
        sure, likely = ([row[v <= share] for (row, _, _), v in zip(self.peaks, q)] for share in (_SURE, _LIKELY))

        def shared(of: list[np.ndarray], r: int, s: int) -> np.ndarray:
            here[of[r]] = True
            both = of[s][here[of[s]]]
            here[of[r]] = False
            return both

        def minute(r: int, row: np.ndarray) -> np.ndarray:
            return self.peaks[r][1][np.searchsorted(self.peaks[r][0], row)].astype(np.float64)

        here = np.zeros(self.n, dtype=bool)
        for r in range(n_runs):
            here[sure[r]] = True
            met = np.array([-1 if s == r else int(np.count_nonzero(here[sure[s]])) for s in range(n_runs)])
            here[sure[r]] = False
            for s in np.argsort(-met, kind="stable")[: _NEAREST if n_runs > 2 * _NEAREST else n_runs].tolist():
                if s == r:
                    continue
                both = shared(sure if met[s] >= _MEET else likely, r, s)
                x, y = minute(s, both), minute(r, both)
                if both.size < _MEET // 2 or float(np.std(x)) < 1e-4:
                    continue
                curve = fit(x, y, r)
                self.clocks[r].append((s, curve, max(finest[r], 1.4826 * float(np.median(np.abs(y - np.interp(x, *curve)))))))
        spreads = [spread for clocks in self.clocks for _, _, spread in clocks]
        self.info.update(aligned_pairs=len(spreads), median_spread_min=round(float(np.median(spreads)), 4) if spreads else None)

    def expect(self, r: int) -> Expected:
        """When the precursors should elute in run r: the mean over the other runs, each weighed by its chance to be right and by how well it tells the time."""
        total, weight, spread, doubt = np.zeros(self.n), np.zeros(self.n), np.zeros(self.n), np.ones(self.n)
        for s, curve, off in self.clocks[r]:
            row, minute, there = self.peaks[s]
            w = there / off ** 2
            total[row] += w * np.interp(minute.astype(np.float64), *curve)
            weight[row] += w
            spread[row] += w * off
            doubt[row] *= 1.0 - there
        with np.errstate(divide="ignore", invalid="ignore"):
            return Expected(total / weight, spread / weight, 1.0 - doubt)


class OtherRuns(Minutes):
    """The first look at all runs. A row stands for a precursor whose target has a peak in one of them (`pair`; `at`: the row of a pair, -1 without one)."""

    def __init__(self, looks: list[Look], n_pairs: int, n_threads: int) -> None:
        self._looks, self._threads = looks, n_threads
        listed = np.zeros(n_pairs, dtype=bool)
        for look in looks:
            listed[look.pair] = True
        self.pair = np.flatnonzero(listed)
        self.at = np.full(n_pairs, -1, dtype=np.int64)
        self.at[self.pair] = np.arange(self.pair.size)
        self._law = ext.RunsPrior(self.pair.size)
        for r in range(len(looks)):
            self._law.add(*self._shows(r), n_threads)
        self._law.learn(n_threads)
        self._last: tuple[int, np.ndarray] = -1, np.zeros(0)
        peaks = []
        for r, look in enumerate(looks):
            row = self.at[look.pair]
            if not look.calibrated:
                peaks.append((row, look.minute, np.zeros(look.pair.size, dtype=np.float64)))
            else:
                own_prior = np.full(look.pair.size, float(look.at_large), dtype=np.float64) if look.at_large is not None else look.protein(look.pair).astype(np.float64)
                peaks.append((row, look.minute, _chance(np.minimum(look.ratio, _REACH) + own_prior)))
        super().__init__(self.pair.size, peaks)
        self.info["effect_law"] = [[round(float(b), 2), round(float(w), 4)] for b, w in zip(self._law.effect, self._law.law) if w > 1e-3]
        self._pattern, self._weight = np.zeros((self.n, looks[0].areas().shape[1])), np.zeros(self.n)
        for r in range(len(looks)):
            row, shares, weight = self._pattern_in(r)
            self._pattern[row] += shares
            self._weight[row] += weight

    def _shows(self, r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of every row in run r: log odds from its protein, log likelihood ratio of its best peak, and whether it was looked for."""
        look, ratio = self._looks[r], np.full(self.pair.size, -np.inf)
        if not look.calibrated:
            return look.protein(self.pair).astype(np.float64), ratio, np.zeros(self.pair.size, dtype=np.uint8)
        ratio[self.at[look.pair]] = np.minimum(look.ratio, _REACH)
        return look.protein(self.pair).astype(np.float64), ratio, np.unpackbits(look.searched, count=self.at.size)[self.pair]

    def prior(self, r: int) -> np.ndarray:
        """Log odds that the precursors are in run r before their peaks there are looked at."""
        if self._last[0] != r:
            self._last = r, self._law.log_odds(*self._shows(r), self._threads)
        return self._last[1]

    def prior_of(self, pair: np.ndarray, r: int) -> np.ndarray:
        """The same for given pairs; from the proteins alone where no run has shown a target."""
        at = self.at[pair]
        out = self._looks[r].protein(pair).astype(np.float64)
        out[at >= 0] = self.prior(r)[at[at >= 0]]
        return out

    def _pattern_in(self, r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rows with a peak in run r, the shares of their fragments there times the chance that the peak is right, and this chance."""
        row, _, there = self.peaks[r]
        area = np.maximum(self._looks[r].areas(), 0.0).astype(np.float64)
        total = area.sum(axis=1)
        weight = np.where(total > 0.0, there, 0.0)
        return row, area * (weight / np.maximum(total, 1e-300))[:, None], weight

    def pattern(self, r: int) -> tuple[np.ndarray, np.ndarray]:
        """Sum of the fragment patterns of every precursor over the other runs, each times its chance to be right, and the sum of these chances."""
        row, shares, weight = self._pattern_in(r)
        pattern, all_weights = self._pattern.copy(), self._weight.copy()
        pattern[row] -= shares
        all_weights[row] -= weight
        return np.maximum(pattern, 0.0), np.maximum(all_weights, 0.0)


def judge_again(
    x: np.ndarray, more: np.ndarray, is_target: np.ndarray, fold: np.ndarray, prior: np.ndarray, vouched: np.ndarray,
    q_values: Callable[[np.ndarray, np.ndarray], np.ndarray], n_threads: int,
) -> np.ndarray | None:
    """Log likelihood ratio, right against chance, of the peaks that a second look found; by judges that never saw their family.

    The first judge learns from targets that the other runs vouch for (`vouched`), whatever this run shows of them, the next ones from
    those that win by prior and evidence together. None if there is too little to learn from."""
    if x.shape[0] == 0:
        return None
    columns = np.flatnonzero(np.concatenate([np.fmax.reduce(x, axis=0) > np.fmin.reduce(x, axis=0), np.ones(more.shape[1], dtype=bool)])).astype(np.int32)
    out = np.zeros(is_target.size)
    for f in range(3):
        train, apply = np.flatnonzero(fold != f), np.flatnonzero(fold == f).astype(np.int32)
        chance, judge = train[~is_target[train]].astype(np.int32), None
        right = train[vouched[train]]
        for turn in range(_ROUNDS):
            if right.size < _FEW or chance.size < _FEW:
                break
            judge = Judge(x, more, right.astype(np.int32), chance, columns, judge, 42 + f + 100 * turn, n_threads)
            if turn + 1 < _ROUNDS:
                right = train[is_target[train] & (q_values(judge(train.astype(np.int32)) + prior[train], train) <= _SURE)]
        if judge is None:
            return None
        out[apply] = judge(apply)
    return out


@dataclass
class Again:
    """One run after the second look. For every library entry with a peak: its log likelihood ratio and its prior log odds, the q-value in the run, and the row of the
    hits of the second look that shows its peak, -1 where the first look's peak stays."""
    entry: np.ndarray
    own: np.ndarray
    prior: np.ndarray
    q: np.ndarray
    hit: np.ndarray
    hits: dict[str, np.ndarray]
    late: np.ndarray            # of every hit: distance from the expected minute, in spreads
    first: np.ndarray           # of every hit: its score before the judge
    info: dict[str, Any]


def look_again(
    r: int, others: OtherRuns, entry: np.ndarray, ratio: np.ndarray, minute: np.ndarray, pair_of: np.ndarray, decoy_rank: np.ndarray,
    keeps_peptide: np.ndarray | None, family: np.ndarray, width: float, m: int, fdr: float, q_in_run: Callable[[np.ndarray, np.ndarray], np.ndarray],
    look: Callable[..., dict[str, np.ndarray]], n_threads: int,
) -> Again:
    """The second look at run r. `entry`, `ratio`, `minute`: the best peaks of the first look, targets and decoys. `keeps_peptide`: decoys that test the modification or
    the charge of their target; their odds against it are others than those of a decoy with another sequence. `width`: of a peak, in minutes. `look`: extracts candidates of library entries."""
    expected = others.expect(r)
    known = np.where(np.isfinite(expected.minute) & (expected.known > _KNOWN), np.minimum(expected.known, 1.0 - 1e-12), 0.0)
    listed = others.at[pair_of]
    asked = np.flatnonzero(listed >= 0)
    asked = asked[known[listed[asked]] > 0.0]
    row = listed[asked]
    one, two, hit = np.full(pair_of.size, -np.inf), np.full(pair_of.size, -np.inf), np.full(pair_of.size, -1, dtype=np.int64)
    one[entry] = np.minimum(ratio, _REACH)
    hits = look(r, asked, expected.minute[row], expected.spread[row], *(x[row] for x in others.pattern(r))) if (others._looks[r].calibrated and asked.size) else {}
    late = first = np.zeros(0)
    if hits:
        e = hits["prec_idx"].astype(np.int64)
        k = listed[e]
        off = np.abs(hits["rt_apex"].astype(np.float64) - expected.minute[k])
        late, first = off / expected.spread[k], hits["rank_score"].astype(np.float64)
        first = first - 1.027660372822083 * late
        best = np.asarray(ext.best_peak_contiguous(np.arange(e.size, dtype=np.int32), np.ascontiguousarray(first), hits["peak_rank"], e), dtype=np.int64)
        e, k, off = e[best], k[best], off[best]
        when = np.full(pair_of.size, np.nan)
        when[entry] = minute
        same = np.abs(when[e] - hits["rt_apex"][best]) <= width             # what the first look found there: its row stays, its judgment is one more column
        is_t, prior = decoy_rank[e] == 0, others.prior(r)[k]
        plain = np.ones(e.size, dtype=bool) if keeps_peptide is None else ~keeps_peptide[e]
        with np.errstate(over="ignore"):
            fold = (((family[pair_of[e]].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)) % np.uint64(3)).astype(np.int64)
        judged = judge_again(
            np.ascontiguousarray(hits["X_base"][best]),
            np.column_stack([late[best], off / width, known[k], np.where(same, one[e], np.nan), *([hits["more"][best]] if "more" in hits else [])]).astype(np.float32),
            is_t, fold, prior, is_t & (prior >= math.log(_VOUCHED[0] / (1.0 - _VOUCHED[0]))) & (known[k] >= _VOUCHED[1]),
            lambda score, rows: q_in_run(score, e[rows]), n_threads,
        )
        if judged is not None:
            cal_two = np.full(judged.size, -np.inf, dtype=np.float64)
            for f in range(3):
                te = fold == f
                tr = (~te) & plain
                if not te.any():
                    continue
                law_f = ScoreRatio(judged[tr], is_t[tr], prior[tr], m, True)
                if law_f.valid:
                    cal_two[te] = np.minimum(law_f(judged[te]), _REACH)
            two[e], hit[e] = cal_two, np.where(same, -1, best)
    entry = np.flatnonzero(np.isfinite(one) | np.isfinite(two))
    k = listed[entry]
    c, prior = np.zeros(entry.size), (others.prior_of(pair_of[entry], r) if others._looks[r].calibrated else np.zeros(entry.size))
    if hits:
        c[k >= 0] = known[k[k >= 0]]
    c = np.where(np.isfinite(two[entry]), c, 0.0)
    with np.errstate(divide="ignore"):
        stays, moves = np.log1p(-c) + one[entry], np.log(c) + two[entry]
    own = np.logaddexp(stays, moves)
    # What the first look is sure of, target or decoy, is settled. The others compete once more with all that is known.
    q, there = np.ones(entry.size), np.isfinite(one[entry])
    if there.any():
        q[there] = q_in_run(one[entry[there]] + prior[there], entry[there])
    settled = np.zeros(int(pair_of.max(initial=-1)) + 1, dtype=bool)
    settled[pair_of[entry[q <= fdr]]] = True
    open_ = ~settled[pair_of[entry]]
    own[~open_] = one[entry[~open_]]
    if open_.any():
        q[open_] = q_in_run(own[open_] + prior[open_], entry[open_])
    chosen = np.where(open_ & (moves > stays), hit[entry], -1)
    # What only the second look has found stays if it has a chance.
    order = np.argsort(own + prior, kind="stable")
    share = np.cumsum(_chance((own + prior)[order]))
    keep = there.copy()
    if entry.size:
        keep[order[np.searchsorted(share, _LOST * share[-1]):]] = True
    keep &= there | (chosen >= 0)
    info = {"looked_for": int((decoy_rank[asked] == 0).sum()), "found_again": int(np.count_nonzero(chosen >= 0))}
    return Again(entry[keep], own[keep], prior[keep], q[keep], chosen[keep], hits, late, first, info)

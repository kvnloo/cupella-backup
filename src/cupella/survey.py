"""Precursors in the survey scans of data-dependent runs: how much of each there is, and a second look at every run for what the others have identified.

Which precursors the instrument picks for a fragment spectrum is partly chance. One that another run has identified leaves its isotopes in
the survey scans of this one as well, at the minute that the precursors common to both tell. It is looked for there, and so are copies of
it that are moved by whole nucleons to masses at which peptides are as frequent, but nobody expects this one. Of a precursor that is absent
there are only chance peaks, no better than those of its copies, so counting the copies gives the share of false transfers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _cupella_ext as ext
from .calibration import fit_error_core
from .fdr import multi_knockoff_qvalues
from .runs import Minutes, judge_again

_COPIES = 11, -7, 19            # nucleons by which the copies of a precursor are moved: their envelopes do not touch
_NUCLEON = 1.000495             # usual distance between the masses of peptides that differ by one nucleon
_SPREADS = 5.0                  # a precursor is looked for within so many spreads of its expected minute
_BEST = 3                       # of its peaks there that are weighed against each other
_FEW = 20                       # mass errors that are too few to learn from
_TURNS = 12                     # at most, until the width of the peaks is known


@dataclass
class Precursors:
    """What to look for in survey scans. `voltage`: of ion mobility (or slice of mobility) at which a precursor was selected; NaN without."""
    mz: np.ndarray
    charge: np.ndarray
    voltage: np.ndarray

    def of(self, k: Any, moved: np.ndarray | float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.mz[k] + moved * _NUCLEON / self.charge[k], self.charge[k], self.voltage[k]


class Survey:
    """The survey scans of one run. `shift`, `tol`: mass error of an ion there in ppm, what is common to all and how much more it may be. `width`: standard deviation of the
    elution peaks in minutes, 0 until it is learned."""

    def __init__(self, run: Any, shift_ppm: float, tol_ppm: float, n_threads: int, width: float = 0.0) -> None:
        self.run, self.shift, self.tol, self.width, self.cycle, self._threads = run, shift_ppm, tol_ppm, width, float(ext.survey_cycle(run)), n_threads

    def _how(self) -> dict[str, Any]:
        return {"tol_ppm": self.tol, "shift_ppm": self.shift, "n_threads": self._threads}

    def learn(self, known: Precursors, minute: np.ndarray) -> None:
        """How exact masses are and how wide elution peaks, from known precursors and the minutes of their spectra. At first `tol` is as wide as in the search."""
        error = ext.survey_errors(self.run, *known.of(slice(None)), minute, self.tol, self.shift)
        if error.size < _FEW:
            return self._learn_width(known, minute)
        self.shift = self.shift + fit_error_core(error - self.shift, self.tol)[0]
        self._learn_width(known, minute)
        # A peak is taken for the ion as far from its mass as peaks are more frequent there than about the copies, where no ion is expected. The weaker half
        # teaches this: a strong ion scatters less, and nothing else is seen beside it.
        amount = self.at(known, minute)[1]
        seen_ms1 = amount > 0.0
        if int(seen_ms1.sum()) >= _FEW:
            weak = np.flatnonzero(seen_ms1 & (amount <= np.median(amount[seen_ms1])))
            error, *others = (ext.survey_errors(self.run, *known.of(weak, float(c)), minute[weak], self.tol, self.shift) for c in (0, *_COPIES))
            if error.size >= _FEW:
                off = np.abs(np.concatenate([error, *others]) - self.shift)
                order = np.argsort(off, kind="stable")
                walk = np.cumsum(np.where(order < error.size, 1.0, -1.0 / len(_COPIES)))
                top_k = int(np.argmax(walk))
                if float(walk[top_k]) >= 2.0 * math.sqrt(float(error.size)):
                    lo_off = float(off[order[top_k]])
                    hi_off = float(off[order[top_k + 1]]) if top_k + 1 < order.size else self.tol
                    new_tol = 0.5 * (lo_off + hi_off)
                    if math.isfinite(new_tol) and new_tol > 0.0:
                        self.tol = new_tol
                        self._learn_width(known, minute)

    def _learn_width(self, known: Precursors, minute: np.ndarray) -> None:
        """From the stronger half, at half of their height. What is read grows until most peaks fit into it."""
        width = self.width if self.width > 0.0 else 2.0 * self.cycle
        prev_cut = int(minute.size) + 1
        for _ in range(_TURNS if self.cycle > 0.0 and minute.size else 0):
            _, amount, _, full = ext.survey_at(self.run, *known.of(slice(None)), minute, sigma=width, **self._how()).T
            pos = amount > 0.0
            if not pos.any():
                break
            strong = pos & (amount >= np.median(amount[pos]))
            if not strong.any():
                break
            last = width
            n_cut = int(np.sum(full[strong] < 0.0))
            if n_cut > 0.5 * int(strong.sum()):
                if n_cut >= prev_cut:
                    self.width = last
                    break
                prev_cut = n_cut
                width = 2.0 * last
            else:
                good = strong & (full > 0.0)
                if not good.any():
                    self.width = last
                    break
                width = max(0.5 * self.cycle, float(np.median(full[good])) / math.sqrt(8.0 * math.log(2.0)))
            self.width = width
            if abs(width / last - 1.0) < 0.01:
                break

    def at(self, which: Precursors, minute: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Minute, amount and mass error (ppm) of the peak to which every minute belongs. The amount is 0 where there is none."""
        if self.width <= 0.0:
            return minute.copy(), np.zeros(minute.size), np.zeros(minute.size)
        apex, amount, error, _ = ext.survey_at(self.run, *which.of(slice(None)), minute, sigma=self.width, **self._how()).T
        return apex, amount, error

    def near(self, which: Precursors, k: np.ndarray, moved: np.ndarray, minute: np.ndarray, off: np.ndarray) -> dict[str, np.ndarray]:
        """The best peaks of the precursors `k`, or of copies of them, within `off` minutes of a minute."""
        return ext.survey_peaks(self.run, *which.of(k, moved), minute - off, minute + off, sigma=self.width, most=_BEST, **self._how())


@dataclass
class Found:
    """What the second look has found in one run. Rows: precursors that pass, with minute, amount and q-value. `score`: of the best peak of all precursors
    and their copies (precursors x (1 + copies)), log likelihood ratio of right against chance; -inf where none was looked for or found."""
    precursor: np.ndarray
    minute: np.ndarray
    amount: np.ndarray
    q: np.ndarray
    score: np.ndarray


def look_for_missing(r: int, table: Minutes, survey: Survey, which: Precursors, own: np.ndarray, minute_here: np.ndarray, error_ppm: np.ndarray, fold: np.ndarray, fdr: float, n_threads: int) -> Found | None:
    """Looks in run r for the precursors that other runs have identified. Tables of precursors by runs: `own`, those that a run has identified itself, and
    `error_ppm`, their mass errors in its survey scans. Those of run r (`minute_here`: of their peaks) are looked for as well and teach what a right peak is
    like. None if nothing is known, or if the survey scans show nothing near it."""
    expected = table.expect(r)
    k = np.flatnonzero(np.isfinite(expected.minute))
    if k.size == 0 or survey.width <= 0.0:
        return None
    m, others, mine = len(_COPIES), np.arange(own.shape[1]) != r, own[k, r]
    minute, spread = expected.minute[k], expected.spread[k]
    row, copy = np.tile(np.arange(k.size), m + 1), np.repeat(np.arange(m + 1), k.size)
    hits = survey.near(which, k[row], np.array([0, *_COPIES])[copy], minute[row], (_SPREADS * spread + survey.width)[row])
    asked = hits["request"]
    if asked.size == 0:
        return None
    late = np.abs(hits["minute"] - minute[row[asked]])
    first = hits["x"][:, _ALIKE] * hits["x"][:, _HEIGHT] - 0.5 * late / spread[row[asked]]
    order = np.lexsort((hits["peak_rank"], -first, asked))
    best = order[np.flatnonzero(np.diff(asked[order], prepend=-1))]
    at, is_t, x = row[asked[best]], copy[asked[best]] == 0, np.ascontiguousarray(hits["x"][best])
    # A precursor has nearly the same mass error in every run, once what a run adds to all is taken off.
    has_err = own & np.isfinite(error_ppm)
    usual = np.array([float(np.median(error_ppm[has_err[:, s], s])) if has_err[:, s].any() else 0.0 for s in range(own.shape[1])])
    known = has_err[k][:, others]
    n_known = known.sum(axis=1)
    error = usual[r] + np.where(n_known > 0, np.where(known, (error_ppm - usual)[k][:, others], 0.0).sum(axis=1) / np.maximum(n_known, 1), 0.0)
    more = np.column_stack([
        late[best] / spread[at], late[best] / survey.width, spread[at] / survey.width, np.abs(x[:, _PPM] - error[at]), known.sum(axis=1)[at], which.charge[k][at], which.mz[k][at] * which.charge[k][at],
    ]).astype(np.float32)
    seen = is_t & mine[at] & (minute_here[k][at] >= hits["first"][best]) & (minute_here[k][at] <= hits["last"][best])
    judged = judge_again(x, more, is_t, fold[k][at], np.zeros(best.size), seen, lambda score, rows: multi_knockoff_qvalues(score, is_t[rows], at[rows], m)[0], n_threads)
    if judged is None:                                      # too few peaks of either kind to learn from: what made each the best of its precursor serves
        judged = first[best]
    new = np.flatnonzero(~mine[at])
    q, won = multi_knockoff_qvalues(judged[new], is_t[new], at[new], m)
    score = np.full((own.shape[0], m + 1), -np.inf)
    score[k[at[new]], copy[asked[best[new]]]] = judged[new]
    passes = won & is_t[new] & (q <= fdr) & (hits["amount"][best[new]] > 0.0)
    h = best[new[passes]]
    return Found(k[at[new[passes]]], hits["minute"][h], hits["amount"][h], q[passes], score)


_COLUMNS = ext.survey_peak_columns()
_PPM, _ALIKE, _HEIGHT = (_COLUMNS.index(c) for c in ("ppm", "iso_cos_area", "log_apex"))


def groups_seen(score: np.ndarray, group: np.ndarray, n_groups: int, fdr: float) -> np.ndarray:
    """Protein groups that a run shows in its survey scans: each is as sure as its best precursor, against the best of as many copies. `group`: of every
    precursor, -1 for those that do not count here."""
    m = score.shape[1] - 1
    best = np.full((n_groups, m + 1), -np.inf)
    k = np.flatnonzero(group >= 0)
    np.maximum.at(best, group[k], score[k])
    row, copy = np.nonzero(np.isfinite(best))
    q, won = multi_knockoff_qvalues(best[row, copy], copy == 0, row, m)
    seen = np.zeros(n_groups, dtype=bool)
    seen[row[won & (copy == 0) & (q <= fdr)]] = True
    return seen

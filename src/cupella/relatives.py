"""Is it this peptide, or one that differs from it in a residue or two?

The protein of another species, or a variant that the database lacks, leaves spectra in which most fragments are those of a peptide in the database. No decoy
resembles the true peptide as much, so counting decoys says nothing about such errors. They get a count of their own. Every match is weighed against all peptides
that differ from it in one or two residues and that the precursor mass admits, each as often as evolution makes that exchange (relatives.hpp). How far these
ratios can be believed is told by relatives that do not exist, those of another peptide of the same length. As many matches are relatives as stand out more
clearly than those do, and that number says how far the sample is from the database: the share of residues that differ. Two exchanges in a peptide are then as rare
as its square, and what cannot be told from the match by its fragments is doubted where exchanges are common, as in a search against another species, and trusted
where they are not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .calibration import fit_error_core
from .fdr import match_error
from .mixture import match_table
from .ptm import fit_curves

COLUMNS = ("amides", "one_acid", "two_acids", "one_exchange", "two_exchanges", "one_of_another", "two_of_another", "admits_one", "admits_two")
_TEACHERS = 2000                # matches that show how strong fragments are seen
_COMPARED = 20_000              # matches of a run, at most, that are weighed against the relatives of another peptide as well
_ROUNDS = 100                   # at most, until the shares stay the same
_USUAL = 0.01                   # share of residues in which a species differs from another in question, to weigh one exchange against two; 0.001 to 0.1 count as many relatives
_SANOV_CUT = -2.0 * math.log(0.01)      # finite-sample Sanov binomial KL bound at p0 = 0.5 preventing pure same-species false triggers


def _some(rows: np.ndarray, most: int) -> np.ndarray:
    """At most so many of the rows, evenly spaced."""
    return rows if rows.size <= most else rows[np.unique(np.linspace(0, rows.size - 1, most).astype(np.int64))]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x <= -700.0, 0.0, 1.0 / (1.0 + np.exp(-np.clip(x, -700.0, 700.0))))


def weigh(run: Any, psms: pd.DataFrame, fold: np.ndarray, sure: np.ndarray, models: Any, cal: Any, unmixed: Any | None, mod_mass: np.ndarray, proton: float, n_threads: int) -> np.ndarray:
    """COLUMNS of every match. The first matches of all spectra come first, those found in what the first left (`co_isolated`) after them. `sure`: matches that teach."""
    first = int(np.count_nonzero(~psms["co_isolated"].to_numpy(dtype=bool)))
    teach = np.flatnonzero(sure[:first])
    some = _some(teach, _TEACHERS)
    curves = fit_curves(*(np.asarray(v) for v in models.own_fragments(run, match_table(psms.iloc[some], mod_mass), fold[some], None)))
    error = psms["pre_ppm"].to_numpy(dtype=np.float64)[teach[psms["isotope_err"].to_numpy()[teach] == 0]]
    centre, spread, chance = fit_error_core(error, float(cal.pre_tol_ppm)) if error.size >= 20 else (0.0, float(cal.pre_sigma_ppm), 0.05)
    errors = centre, spread, (chance * error.size + 1.0) / (error.size + 2.0), float(cal.pre_tol_ppm)
    mass = (psms["exp_mz"].to_numpy(dtype=np.float64) - proton) * psms["charge"].to_numpy(dtype=np.float64)
    compare = np.zeros(len(psms), dtype=np.uint8)
    sure_idx = np.flatnonzero(sure)
    if sure_idx.size >= _COMPARED:
        compare[_some(sure_idx, _COMPARED)] = 1
    else:
        # Ensure rows promoted into post-rescoring `sure` (e.g. after agreement/multi-run pooling when pre-rescoring train_hit is empty/sparse)
        # still have valid `another` comparisons, selected strictly by label-free base_score.
        compare[sure_idx] = 1
        need = min(_COMPARED, len(psms)) - int(sure_idx.size)
        if need > 0 and "base_score" in psms.columns:
            rem = np.flatnonzero(compare == 0)
            if rem.size <= need:
                compare[rem] = 1
            else:
                bs = np.nan_to_num(psms["base_score"].to_numpy(dtype=np.float64)[rem], nan=-1e30, neginf=-1e30, posinf=1e30)
                top = rem[np.argpartition(-bs, need - 1)[:need]]
                compare[top] = 1
    return np.concatenate([
        np.asarray(models.relatives(run, match_table(psms.iloc[a:b], mod_mass), fold[a:b], mass[a:b], compare[a:b], curves, errors, cal.iso_log_prior, claims, n_threads))
        for a, b, claims in ((0, first, None), (first, len(psms), unmixed)) if b > a
    ])


@dataclass
class Doubts:
    """`log_odds`: that a relative is there against the match; `deamidated`: probability that a right match has lost an amide."""
    log_odds: np.ndarray
    deamidated: np.ndarray
    info: list[dict[str, Any]] = field(default_factory=list)        # of every run

    @property
    def relative(self) -> np.ndarray:
        """Probability that a relative is there and not the match."""
        return _sigmoid(self.log_odds)

    def lower(self, log_odds: np.ndarray) -> np.ndarray:
        """Log odds that a match is right against chance, with the relatives as a second way to be wrong."""
        return -np.logaddexp(-log_odds, self.log_odds)


def doubts(w: np.ndarray, sure: np.ndarray, run: np.ndarray, n_runs: int, alone: np.ndarray | None = None) -> Doubts:
    """From the COLUMNS of the matches of all runs; `sure`: those from which the shares of deamidated and of exchanged residues of a run are learned.

    When `alone` (log-odds of being a real match vs chance) is provided, `doubt` (calibrated strictly on `sure` matches, i.e. conditional on not-chance)
    is damped smoothly by `P(not chance) = sigmoid(alone)` so out-of-distribution low-scoring decoys/chance matches never distort MatchOdds."""
    out = Doubts(np.full(len(w), -np.inf), np.zeros(len(w)))
    alone_arr = None if alone is None else np.asarray(alone, dtype=np.float64)
    for r in range(n_runs):
        rows = np.flatnonzero(run == r)
        a_r = None if alone_arr is None else alone_arr[rows]
        out.log_odds[rows], out.deamidated[rows], info = _in_run(w[rows].astype(np.float64), sure[rows], a_r)
        out.info.append(info)
    return out


def _solve_exchanged(found: float, one: np.ndarray, two: np.ndarray) -> float:
    """Solve sum_i (e*a1_i + 2*e^2*a2_i) / (1 + e*a1_i + e^2*a2_i) == found for e = p/(1-p) in [0, 1] (p in [0, 0.5]) by monotone bisection."""
    one = np.maximum(0.0, np.nan_to_num(one, nan=0.0, posinf=0.0, neginf=0.0))
    two = np.maximum(0.0, np.nan_to_num(two, nan=0.0, posinf=0.0, neginf=0.0))

    def expected(e: float) -> float:
        e1 = e * one
        e2 = (e * e) * two
        return float(((e1 + 2.0 * e2) / (1.0 + e1 + e2)).sum())

    top = expected(1.0)
    if not (found > 0.0 and top > 0.0):
        return 0.0
    if found >= top:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if expected(mid) < found:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _in_run(w: np.ndarray, sure: np.ndarray, alone: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    n, acid, there, another, admits = w[:, 0], w[:, 1:3], w[:, 3:5], w[:, 5:7], w[:, 7:9]
    compared = sure & ~np.isnan(another[:, 0])
    if not compared.any():
        return np.full(len(w), -np.inf), np.zeros(len(w)), {}
    with np.errstate(divide="ignore", invalid="ignore"):
        acid = np.where(np.isfinite(acid), acid, -np.inf)
        rate, amides = 0.01, max(1.0, float(n[sure].sum()))
        for _ in range(_ROUNDS):
            none, lost, before = n * math.log1p(-rate), math.log(rate) - math.log1p(-rate), rate
            own = np.logaddexp(none, np.logaddexp(none + lost + acid[:, 0], none + 2.0 * lost + acid[:, 1]))        # the match as it stands or with acids in place of amides
            rate = min(0.5, max(1e-9, float((np.exp(none + lost + acid[:, 0] - own) + 2.0 * np.exp(none + 2.0 * lost + acid[:, 1] - own))[sure].sum()) / amides))
            if abs(rate - before) < 1e-4 * before:
                break
        there = np.where(np.isfinite(there) & np.isfinite(own[:, None]), there - own[:, None], -np.inf)
        another_c = np.where(np.isfinite(another[compared]) & np.isfinite(own[compared, None]), another[compared] - own[compared, None], -np.inf)

        def odds(v: np.ndarray, share: float) -> np.ndarray:
            return np.logaddexp(math.log(share) + v[:, 0], 2.0 * math.log(share) + v[:, 1])

        # Of the sure matches as many are relatives as stand out more clearly than relatives that do not exist,
        # gated by the exact finite-sample Sanov binomial KL bound at p0 = 0.5 so pure same-species noise walks do not fire.
        real, fake = odds(there[compared], _USUAL), np.sort(odds(another_c, _USUAL))
        order = np.argsort(-real, kind="stable")
        above, chance = np.arange(1.0, order.size + 1.0), 1.0 + fake.size - np.searchsorted(fake, real[order], side="left")
        n_tot = above + chance
        phat = above / n_tot
        kl = np.where(phat > 0.5, 2.0 * n_tot * (phat * np.log(2.0 * phat) + (1.0 - phat) * np.log(np.maximum(1e-300, 2.0 * (1.0 - phat)))), 0.0)
        found = float(np.max(np.where((2.0 * chance <= above) & (kl >= _SANOV_CUT), above - chance, 0.0)))
        single = np.nan_to_num(np.exp(math.log(_USUAL) + there[compared, 0] - real), nan=0.0, posinf=0.0, neginf=0.0)[order[: int(round(found))]]
        found *= (2.0 - float(single.mean())) if single.size else 1.0
        # That many exchanges among as many as the search would admit: the odds e = p/(1-p) in [0, 1] that a residue differs.
        exchanged = _solve_exchanged(found, admits[compared, 0], admits[compared, 1]) if found > 0.0 else 0.0
        doubt = np.full(len(w), -np.inf)
        if exchanged > 0.0:
            # The ratios are believed as far as relatives that do not exist allow (with 1 virtual top fake twin matching Barber-Candès +1 smoothing).
            mine, theirs = odds(there, exchanged), odds(another_c, exchanged)
            mine_c = mine[compared]
            top_fake = max(float(np.max(mine_c)), float(np.max(theirs)))
            seen = np.maximum(np.concatenate([mine_c, theirs, np.array([top_fake])]), -700.0)
            seen_is_t = np.concatenate([np.ones(mine_c.size, dtype=bool), np.zeros(theirs.size + 1, dtype=bool)])
            wrong = np.clip(match_error(seen, seen_is_t, 1, None, np.maximum(mine, -700.0)), 1e-12, 1.0)
            doubt = np.minimum(mine, np.log1p(-wrong) - np.log(wrong))
            doubt = np.where(np.isnan(doubt), -np.inf, doubt)
            if alone is not None:
                # Damp conditional P(relative | not chance) by P(not chance) = sigmoid(alone) so OOD chance/decoy rows never stretch to -48 in MatchOdds.
                p_eff = np.clip(_sigmoid(alone) * _sigmoid(doubt), 0.0, 1.0 - 1e-12)
                doubt = np.where(p_eff > 1e-300, np.log(p_eff) - np.log1p(-p_eff), -np.inf)
    relative = _sigmoid(doubt)
    deam = np.where(np.isfinite(own), 1.0 - np.exp(np.minimum(0.0, none - own)), 0.0)
    return doubt, deam, {"deamidated": round(rate, 5), "exchanged": round(exchanged / (1.0 + exchanged), 6), "expected_relatives": round(float(relative[sure].sum()), 1)}


def with_relatives(q: np.ndarray, score: np.ndarray, is_target: np.ndarray, relative: np.ndarray) -> np.ndarray:
    """q-values that count the expected relatives among the targets of at least this score besides the chance matches."""
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.size == 0:
        return q_arr.copy()
    rel = np.clip(np.nan_to_num(np.asarray(relative, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    if not np.any(rel > 0.0):
        return q_arr.copy()
    order = np.lexsort((rel, -score))
    t = is_target[order].astype(np.float64)
    both = q_arr[order] + np.cumsum(t * rel[order]) / np.maximum(np.cumsum(t), 1.0)
    last = np.flatnonzero(np.append(np.diff(score[order]) != 0.0, True))        # equal scores share their fate
    least = np.minimum.accumulate(both[last][::-1])[::-1]
    out = np.empty(q_arr.size, dtype=np.float64)
    out[order] = np.minimum(1.0, least[np.searchsorted(last, np.arange(q_arr.size))])
    return np.maximum(q_arr, out)

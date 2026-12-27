"""Evidence from the surroundings of a peptide: the other peptides of its proteins.

The rescoring looks at one match at a time. Whether other peptides of the same protein are in the sample is evidence as well,
often the stronger one, but it must not favour targets: siblings that are truly there would help a false target and never its
decoys. So the evidence belongs to the PAIR. It is driven strictly by label-free winning scores W_p = max_r S_{p, r} across
the target and all m paired decoys, cross-fitted over protein-component-disjoint folds so neither cyclic belief propagation
nor in-sample PAVA can leak a peptide's own target/decoy label into its prior or score ratio.

The log odds that a match is right are the log likelihood ratio of its score plus the prior term of its peptide (prior log-odds
in DIA where each candidate has one row; log prior probability in DDA where false chance matches also occur on present peptides).
Both are learned from the data by maximum likelihood without assuming a shape (prior_core.hpp); there is no weight between them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _cupella_ext as ext

_LOG_RATIO_LIMIT = 40.0
_N_CV_FOLDS = 3


@dataclass
class SearchSpace:
    """Which peptides occur in which proteins: peptide p in protein[offset[p]:offset[p + 1]]."""
    offset: np.ndarray
    protein: np.ndarray
    searched: np.ndarray        # peptides of every protein that were searched, listed in `offset` or not
    n_searched: int             # and in all

    @classmethod
    def complete(cls, offset: np.ndarray, protein: np.ndarray, n_proteins: int) -> "SearchSpace":
        """A space whose peptides are all listed."""
        return cls(np.asarray(offset, dtype=np.int64), np.asarray(protein, dtype=np.int32), np.bincount(protein, minlength=n_proteins).astype(np.int64), int(offset.size) - 1)


class ScoreRatio:
    """Log likelihood ratio of a score, true against false, learned from targets and decoys with known prior log odds."""

    def __init__(self, score: np.ndarray, is_target: np.ndarray, log_odds: np.ndarray, m: int, single: bool) -> None:
        at, value, slope = ext.score_ratio(
            np.ascontiguousarray(score, dtype=np.float64),
            np.ascontiguousarray(is_target, dtype=np.uint8),
            np.ascontiguousarray(log_odds, dtype=np.float64),
            float(m),
            bool(single),
        )
        self.at, self.value, self.slope = np.asarray(at, dtype=np.float64), np.asarray(value, dtype=np.float64), float(slope)
        span_ok = self.at.size >= 2 and float(self.at[-1] - self.at[0]) > 1e-6 * max(1.0, abs(float(self.at[0])))
        self.valid = bool(span_ok and np.isfinite(self.slope) and (self.slope > 0.0 or (self.slope == 0.0 and float(self.value[-1]) > float(self.value[0]))))

    def __call__(self, score: np.ndarray) -> np.ndarray:
        s = np.asarray(score, dtype=np.float64)
        out = np.interp(s, self.at, self.value)
        below, above = s < self.at[0], s > self.at[-1]
        if below.any():
            out[below] = self.value[0] + self.slope * (s[below] - self.at[0])
        if above.any():
            out[above] = self.value[-1] + self.slope * (s[above] - self.at[-1])
        return np.clip(out, -_LOG_RATIO_LIMIT, _LOG_RATIO_LIMIT)


def _component_folds(
    obs_peps: np.ndarray,
    win_score: np.ndarray,
    space: SearchSpace,
    n_folds: int = _N_CV_FOLDS,
) -> np.ndarray:
    """Assign each observed peptide to a deterministic connected-component fold in 0..n_folds-1.

    Invariant to protein ID relabelling, row permutation, unlisted-peptide renumbering, and target/decoy swaps
    because active connected components are ordered strictly by their unordered label-free winning scores W_p.
    """
    n_obs = int(obs_peps.size)
    if n_obs == 0:
        return np.empty(0, dtype=np.int8)
    off = np.asarray(space.offset, dtype=np.int64)
    prot = np.asarray(space.protein, dtype=np.int32)
    parent = list(range(n_obs))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    prot_first: dict[int, int] = {}
    for oi, p in enumerate(obs_peps.tolist()):
        a = int(off[p])
        b = int(off[p + 1])
        if a < b:
            for g in prot[a:b].tolist():
                prev = prot_first.get(g)
                if prev is None:
                    prot_first[g] = oi
                else:
                    ra, rb = _find(prev), _find(oi)
                    if ra != rb:
                        parent[rb] = ra

    comp_members: dict[int, list[int]] = {}
    for oi in range(n_obs):
        comp_members.setdefault(_find(oi), []).append(oi)

    # Sort active components by descending (max W_p, 2nd max W_p, size) for label-free, relabel-invariant stratification
    ws = win_score.tolist()
    ranked = []
    for root, members in comp_members.items():
        if len(members) == 1:
            w1 = ws[members[0]]
            w2 = -1e300
        else:
            w1 = -1e300
            w2 = -1e300
            for oi in members:
                v = ws[oi]
                if v >= w1:
                    w2 = w1
                    w1 = v
                elif v > w2:
                    w2 = v
        ranked.append((w1, w2, len(members), root))
    ranked.sort(key=lambda t: (-t[0], -t[1], -t[2]))

    folds = np.empty(n_obs, dtype=np.int8)
    for idx, (_, _, _, root) in enumerate(ranked):
        f = idx % n_folds
        for oi in comp_members[root]:
            folds[oi] = f

    # If one giant component dominates (>=85% of observed peptides or <3 components), fall back to peptide round-robin
    counts = np.bincount(folds, minlength=n_folds)
    if len(ranked) < n_folds or int(counts.min()) < 16 or int(counts.max()) > int(0.85 * n_obs):
        ord_p = np.argsort(-win_score, kind="mergesort")
        folds = np.empty(n_obs, dtype=np.int8)
        folds[ord_p] = (np.arange(n_obs) % n_folds).astype(np.int8)
    return folds


class MatchOdds:
    """Log odds that a match is right, from its score and from the other peptides of its proteins.

    `peptide`: the target peptide behind every row (its own for a decoy). `single`: every candidate has one row, not one per
    spectrum. Uses label-free winning peptide scores W_p = max_r S_{p, r} and 3-fold component-disjoint cross-fitting so
    cyclic belief propagation and PAVA never leak a peptide's own target/decoy label.
    """

    def __init__(self, score: np.ndarray, is_target: np.ndarray, peptide: np.ndarray, space: SearchSpace, m: int, single: bool, n_threads: int) -> None:
        self.info: dict[str, Any] = {}
        self.log_odds: np.ndarray | None = None
        self.at_large = -math.inf               # log odds that a peptide is there, whichever it is
        self.single = bool(single)
        self._fold_ratios: list[ScoreRatio] = []
        self._pep_fold: np.ndarray | None = None
        self.ratio: ScoreRatio | None = None

        score_a = np.asarray(score, dtype=np.float64)
        ist_a = np.asarray(is_target, dtype=bool)
        pep_a = np.asarray(peptide, dtype=np.int64)
        n_pep_space = int(space.offset.size) - 1
        if m <= 0 or score_a.size == 0 or n_pep_space <= 0:
            return

        # Collapse each observed peptide to its label-free winning score W_p = max_r S_{p, r} and winner indicator I_p.
        # Exact ties between best target and best decoy are treated as non-target (label-free conservative symmetry).
        t_max = np.full(n_pep_space, -np.inf, dtype=np.float64)
        d_max = np.full(n_pep_space, -np.inf, dtype=np.float64)
        if ist_a.any():
            np.maximum.at(t_max, pep_a[ist_a], score_a[ist_a])
        if (~ist_a).any():
            np.maximum.at(d_max, pep_a[~ist_a], score_a[~ist_a])
        w_all = np.maximum(t_max, d_max)
        obs_peps = np.flatnonzero(np.isfinite(w_all)).astype(np.int64)
        if obs_peps.size < 32:
            return
        w_obs = w_all[obs_peps]
        i_obs = t_max[obs_peps] > d_max[obs_peps]

        obs_folds = _component_folds(obs_peps, w_obs, space, _N_CV_FOLDS)
        pep_fold = np.full(n_pep_space, -1, dtype=np.int8)
        pep_fold[obs_peps] = obs_folds

        # Out-of-fold label-free Bayes factor seen[p] from W_p = max_r S_{p, r}:
        # Only 1/(1+m) of absent peptides are won by target, so P(T won|W)/P(D won|W) = (1 + (1+m) * odds_present) / m.
        # ScoreRatio(single=False, log_odds=0) fits (1 + 0.5 * L_tilde) / m, so odds_present = L_tilde / (2 * (1 + m)).
        log_norm = math.log(2.0 * float(1 + m))
        seen = np.zeros(n_pep_space, dtype=np.float64)
        zeros_obs = np.zeros(obs_peps.size, dtype=np.float64)
        any_alone_valid = False
        for f in range(_N_CV_FOLDS):
            va = obs_folds == f
            tr = ~va
            if int(tr.sum()) < 16 or not va.any():
                continue
            alone_f = ScoreRatio(w_obs[tr], i_obs[tr], zeros_obs[tr], m, False)
            if alone_f.valid:
                any_alone_valid = True
                seen[obs_peps[va]] = np.exp(np.clip(alone_f(w_obs[va]) - log_norm, -_LOG_RATIO_LIMIT, _LOG_RATIO_LIMIT))
        if not any_alone_valid:
            return

        there = float((seen / (1.0 + seen)).sum())
        if not 1.0 <= there < space.n_searched:             # less than one expected true peptide
            return
        self.at_large = math.log(there / (space.n_searched - there))

        prior, rate, law, sweeps = ext.protein_prior(
            space.offset, space.protein, seen * (space.n_searched - there) / there,
            space.searched, space.n_searched, n_threads,
        )
        prior_a = np.asarray(prior, dtype=np.float64)
        row_folds = pep_fold[pep_a]
        row_prior = prior_a[pep_a]

        fold_ratios: list[ScoreRatio] = []
        for f in range(_N_CV_FOLDS):
            tr_r = row_folds != f
            if int(tr_r.sum()) < 16:
                return
            rf = ScoreRatio(score_a[tr_r], ist_a[tr_r], row_prior[tr_r], m, self.single)
            if not rf.valid:
                return
            fold_ratios.append(rf)

        global_ratio = ScoreRatio(score_a, ist_a, row_prior, m, self.single)
        if not global_ratio.valid:
            return

        self._fold_ratios = fold_ratios
        self._pep_fold = pep_fold
        self.ratio = global_ratio
        self.log_odds = prior_a
        known = np.asarray(law) > 1e-3
        self.info = {
            "expected_peptides": round(there, 1),
            "sweeps": int(sweeps),
            "rate_law": [[round(float(r), 6), round(float(w), 4)] for r, w in zip(np.asarray(rate)[known], np.asarray(law)[known])],
        }

    def __call__(self, score: np.ndarray, peptide: np.ndarray) -> np.ndarray:
        if self.log_odds is None or self.ratio is None or self._pep_fold is None:
            return score
        s = np.asarray(score, dtype=np.float64)
        p = np.asarray(peptide, dtype=np.int64)
        llr = np.empty(s.size, dtype=np.float64)
        rf = self._pep_fold[p]
        for f in range(_N_CV_FOLDS):
            mf = rf == f
            if mf.any():
                llr[mf] = self._fold_ratios[f](s[mf])
        unseen = rf < 0
        if unseen.any():
            llr[unseen] = self.ratio(s[unseen])
        prior_term = self.log_odds[p] if self.single else -np.logaddexp(0.0, -self.log_odds[p])
        return llr + prior_term

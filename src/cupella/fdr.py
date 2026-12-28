"""Entrapment-audited, group-CV rescoring and Multi-Knockoff+ hierarchical FDR."""

from __future__ import annotations

import math

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from scipy.special import roots_jacobi


def multi_knockoff_qvalues(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    n_decoys_per_target: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact paired Multi-Knockoff+ competition (Barber-Candes / Gimenez-Zou).

    For each target-decoy group `pair_id` (1 target + m decoys), select the single highest-scoring
    member (dropping exact ties between target and top decoy to preserve strict exchangeability).
    Then compute the step-up finite-sample FDR-controlling q-values:
        FDR_hat(t) = (1 + D(t)) / (m * max(1, T(t)))
    Returns (q_values_for_all_rows, is_winner_mask). Non-winners receive q = 1.0.
    """
    n = len(scores)
    q_all = np.ones(n, dtype=np.float64)
    winner = np.zeros(n, dtype=bool)
    if n == 0 or n_decoys_per_target <= 0:
        return q_all, winner

    scores = np.asarray(scores, dtype=np.float64)
    is_target = np.asarray(is_target, dtype=bool)
    pair_ids = np.asarray(pair_ids, dtype=np.int64)

    # Fully vectorized best-target and best-decoy per pair_id (O(n log n), zero Python group loop!)
    upids, inv = np.unique(pair_ids, return_inverse=True)
    G = upids.size
    best_t_sc = np.full(G, -np.inf, dtype=np.float64)
    best_t_ix = np.full(G, -1, dtype=np.int64)
    best_d_sc = np.full(G, -np.inf, dtype=np.float64)
    best_d_ix = np.full(G, -1, dtype=np.int64)

    t_idx = np.flatnonzero(is_target)
    if t_idx.size > 0:
        # Sort by (inv, -score, index) so first occurrence per group is max score
        ot = t_idx[np.lexsort((t_idx, -scores[t_idx], inv[t_idx]))]
        gi = inv[ot]
        ft = np.concatenate(([True], gi[1:] != gi[:-1]))
        best_t_ix[gi[ft]] = ot[ft]
        best_t_sc[gi[ft]] = scores[ot[ft]]

    d_idx = np.flatnonzero(~is_target)
    if d_idx.size > 0:
        od = d_idx[np.lexsort((d_idx, -scores[d_idx], inv[d_idx]))]
        gi = inv[od]
        fd = np.concatenate(([True], gi[1:] != gi[:-1]))
        best_d_ix[gi[fd]] = od[fd]
        best_d_sc[gi[fd]] = scores[od[fd]]

    t_wins = best_t_sc > best_d_sc
    d_wins = best_d_sc > best_t_sc
    keep = t_wins | d_wins
    if not keep.any():
        return q_all, winner

    win_idx_a = np.where(t_wins[keep], best_t_ix[keep], best_d_ix[keep])
    win_score_a = np.where(t_wins[keep], best_t_sc[keep], best_d_sc[keep])
    win_is_t_a = t_wins[keep]
    win_pid_a = upids[keep]

    # Sort descending by winning score; tie-break decoys BEFORE targets (conservative!)
    ord_w = np.lexsort((win_pid_a, win_is_t_a.astype(np.int8), -win_score_a))
    t_cum = np.cumsum(win_is_t_a[ord_w], dtype=np.float64)
    d_cum = np.cumsum(~win_is_t_a[ord_w], dtype=np.float64)
    m = float(n_decoys_per_target)
    fdr = (1.0 + d_cum) / (m * np.maximum(1.0, t_cum))
    fdr = np.where(t_cum >= 1.0, fdr, 1.0)
    # Monotone step-up envelope from bottom to top
    q_ord = np.minimum(1.0, np.minimum.accumulate(fdr[::-1])[::-1])

    q_all[win_idx_a[ord_w]] = q_ord
    winner[win_idx_a] = True
    return q_all, winner


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finaliser of uint64 values."""
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def sequence_cv_group_ids(sequences_il: Sequence[str]) -> np.ndarray:
    """Return order-independent uint64 BLAKE2b+SplitMix64 CV group IDs from canonical I/L sequences."""
    from . import _cupella_ext as ext

    return _splitmix64(ext.blake2b_64(list(sequences_il)))


def assign_group_folds(group_ids: np.ndarray, n_folds: int = 3) -> np.ndarray:
    """Deterministic SplitMix-like fold assignment keeping target and all paired decoys in one fold."""
    g = np.asarray(group_ids)
    gu = g if g.dtype == np.uint64 else g.astype(np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        h = (gu * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)
    return (h % np.uint64(n_folds)).astype(np.int32)


def group_cv_rescore(
    features: np.ndarray, base_score: np.ndarray, is_target: np.ndarray, group_ids: np.ndarray, n_decoys_per_target: int,
    n_folds: int = 3, cv_group_ids: np.ndarray | None = None, n_threads: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Log odds that a row is right against chance under the exact Multi-Knockoff `TargetLaw` likelihood.

    Each fold learns a linear `TargetJudge` (`target_law.hpp`) using both residual-from-`line_law` and free-intercept
    (`s_0 = 0`) Type-II Empirical-Bayes Fisher scoring, picking whichever attains strictly higher exact `TargetLaw`
    log-likelihood while keeping every peptide family strictly out of fold and returning `base_score` on pure nulls."""
    from . import _cupella_ext as ext

    base = np.asarray(base_score, dtype=np.float64)
    target = np.ascontiguousarray(is_target, dtype=np.uint8)
    t_bool = target != 0
    _fmax = float(np.finfo(np.float32).max)
    feats = np.asarray(features, dtype=np.float32)
    if feats.ndim == 1:
        feats = feats[:, None]
    x = np.empty((base.size, feats.shape[1] + 1), dtype=np.float32)
    x[:, :-1] = feats
    fin_base = np.isfinite(base)
    base_fallback = np.clip(np.nan_to_num(base, nan=0.0, posinf=_fmax, neginf=-_fmax), -_fmax, _fmax).astype(np.float32)
    out = np.empty(base.size, dtype=np.float64)
    fold = assign_group_folds(group_ids if cv_group_ids is None else cv_group_ids, n_folds=n_folds)
    told: dict[str, Any] = {"n_rows": base.size, "used_rescoring": False, "converged": True, "folds": []}
    for f in range(n_folds):
        learn_mask = fold != f
        learn, judged = np.flatnonzero(learn_mask).astype(np.int32), np.flatnonzero(~learn_mask).astype(np.int32)
        if learn.size == 0 or judged.size == 0:
            return base.copy(), told
        # Strictly out-of-fold C^1 tail-compressed base_score fitted on `learn` rows ONLY
        fin_d = base[learn_mask & (~t_bool) & fin_base]
        if fin_d.size >= 2:
            med_d = float(np.median(fin_d))
            mad_d = max(1e-6, float(np.median(np.abs(fin_d - med_d))))
            fin_learn = base[learn_mask & fin_base]
            q99_u = max(4.0, (float(np.quantile(fin_learn, 0.99)) - med_d) / mad_d) if fin_learn.size else 4.0
            u = np.where(fin_base, (base - med_d) / mad_d, 0.0)
            u_c = np.where(u > q99_u, q99_u + np.log1p(np.maximum(0.0, u - q99_u)),
                  np.where(u < -q99_u, -q99_u - np.log1p(np.maximum(0.0, -u - q99_u)), u))
            x[:, -1] = np.clip(u_c, -_fmax, _fmax).astype(np.float32)
        else:
            x[:, -1] = base_fallback
        judge = ext.TargetJudge(x, base, learn, target, float(n_decoys_per_target), n_threads)
        if not (judge.gain > 0.0):
            return base.copy(), told
        out[judged] = judge.score(x, base, judged, n_threads)
        told["converged"] &= judge.converged
        told["folds"].append({
            "gain_of_base_score": round(judge.gain_of_first, 1),
            "gain": round(judge.gain, 1),
            "precision": round(judge.precision, 3),
            "determined": round(judge.determined, 1),
            "turns": judge.turns,
        })
    told["used_rescoring"] = True
    return out, told


def spectrum_level_mk_qvalues(scores: np.ndarray, is_target: np.ndarray, m: int) -> np.ndarray:
    """Exact Multi-Knockoff+ q-values when each spectrum already outputs 1 competing rank-0 winner."""
    n = scores.size
    if n == 0:
        return np.array([], dtype=np.float64)
    # Sort descending by score; conservative tie-break puts decoys before targets
    ord_idx = np.lexsort((is_target.astype(np.int8), -scores))
    t_cum = np.cumsum(is_target[ord_idx], dtype=np.float64)
    d_cum = np.cumsum(~is_target[ord_idx], dtype=np.float64)
    fdr = (1.0 + d_cum) / (float(m) * np.maximum(1.0, t_cum))
    fdr = np.where(t_cum >= 1.0, fdr, 1.0)
    q_ord = np.minimum(1.0, np.minimum.accumulate(fdr[::-1])[::-1])
    out = np.empty(n, dtype=np.float64)
    out[ord_idx] = q_ord
    return out


def collapse_and_fdr(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    entity_keys: np.ndarray,
    n_decoys_per_target: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse to best observation per (entity_key, decoy_rank/is_target) then run Multi-Knockoff+.

    `entity_keys` uniquely identifies each (target_or_decoy) entity (e.g. (pair_id, decoy_rank) for peptides,
    or (pair_id, decoy_rank, charge) for precursors).
    Returns (q_all_rows, best_row_indices_mask).
    """
    n = len(scores)
    q_all = np.ones(n, dtype=np.float64)
    best_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return q_all, best_mask

    scores = np.asarray(scores, dtype=np.float64)
    # Sort by (entity_key, -score)
    order = np.lexsort((-scores, entity_keys))
    sk = entity_keys[order]
    first = np.concatenate(([True], sk[1:] != sk[:-1]))
    rep_idx = order[first]
    best_mask[rep_idx] = True

    q_rep, _ = multi_knockoff_qvalues(scores[rep_idx], is_target[rep_idx], pair_ids[rep_idx], n_decoys_per_target)
    # Vectorized broadcast entity q-value back to all rows sharing the entity_key
    grp_id = np.cumsum(first) - 1
    q_all[order] = q_rep[grp_id]
    return q_all, best_mask


PROTEIN_COLUMNS = (
    "group_id", "protein_group", "leading_protein", "is_target", "decoy_rank", "score", "protein_q", "is_picked_winner",
    "n_peptides", "n_razor_peptides",
)


def _decoy_share(score: np.ndarray, is_target: np.ndarray, m: int, n_bins: int = 4000, weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Monotone share of decoys among peptides of a given score, as the knots of a curve. None if all scores are equal."""
    x, inv = np.unique(score, return_inverse=True)
    n = np.bincount(inv, weights=weight).astype(np.float64)
    decoys = np.bincount(inv, weights=np.where(is_target, 0.0, 1.0 if weight is None else weight))
    if x.size > n_bins:
        total = np.cumsum(n)
        cuts = np.searchsorted(total, np.linspace(0.0, total[-1], n_bins + 1)[1:-1], side="right")
        edges = np.unique(np.concatenate(([0], cuts, [x.size])))
        if edges.size < 2:
            return None
        n, decoys = np.add.reduceat(n, edges[:-1]), np.add.reduceat(decoys, edges[:-1])
        x = 0.5 * (x[edges[:-1]] + x[edges[1:] - 1])
    fit = isotonic_regression(decoys / n, weights=n, increasing=False)
    return x, np.clip(fit.x, 0.0, m / (m + 1.0))


def match_error(score: np.ndarray, is_target: np.ndarray, m: int, weight: np.ndarray | None = None, at: np.ndarray | None = None) -> np.ndarray:
    """Probability that a target of this score is false, for every score or those of `at`: the decoys there, each with its `weight`, are `m` for every false target."""
    curve, at = _decoy_share(score, is_target, m, weight=weight) if score.size else None, score if at is None else at
    if curve is None:
        return np.zeros(at.size)
    decoys = np.interp(at, *curve)
    return np.clip(decoys / np.maximum(1e-12, 1.0 - decoys) / m, 0.0, 1.0)


def _enough_to_calibrate(is_target: np.ndarray) -> bool:
    return int(is_target.sum()) >= 20 and int((~is_target).sum()) >= 20


@dataclass
class ProteinGroups:
    """Protein groups of an experiment or a run. A cell is one group with one decoy rank (0 = the target)."""
    table: pd.DataFrame         # one row per cell with an observed peptide
    group_of: np.ndarray        # group of every peptide; -1 if it was not observed
    names: np.ndarray           # name of every cell
    q: np.ndarray               # q-value of every cell; 1 without an observed peptide
    n_ranks: int

    def cells(self, peptide: np.ndarray, decoy_rank: np.ndarray) -> np.ndarray:
        """Cell of every (peptide, decoy rank); -1 if the peptide belongs to no group."""
        if self.names.size == 0:
            return np.full(len(peptide), -1, dtype=np.int64)
        group = self.group_of[peptide].astype(np.int64)
        return np.where(group >= 0, group * self.n_ranks + decoy_rank, -1)

    def q_of(self, peptide: np.ndarray, decoy_rank: np.ndarray) -> np.ndarray:
        """q-value of the group of every (peptide, decoy rank); 1 for a peptide without a group."""
        cell = self.cells(peptide, decoy_rank)
        out = np.ones(cell.size, dtype=np.float64)
        out[cell >= 0] = self.q[cell[cell >= 0]]
        return out

    def attested_q_of(self, peptide: np.ndarray, decoy_rank: np.ndarray, cohort_groups: "ProteinGroups") -> np.ndarray:
        """Run-level group q-value, or 1.0 when this run's parsimonious group is disjoint from the cohort group."""
        cell_r = self.cells(peptide, decoy_rank)
        out = np.ones(cell_r.size, dtype=np.float64)
        if cohort_groups.names.size == 0 or self.names.size == 0:
            valid = cell_r >= 0
            out[valid] = self.q[cell_r[valid]]
            return out
        cell_c = cohort_groups.cells(peptide, decoy_rank)
        valid = cell_r >= 0
        if not valid.any():
            return out
        vi = np.flatnonzero(valid)
        cr = cell_r[vi]
        cc = cell_c[vi]
        has_c = cc >= 0
        ok = np.ones(vi.size, dtype=bool)
        if has_c.any():
            hi = np.flatnonzero(has_c)
            n_r = int(self.names.size)
            packed = cc[hi].astype(np.int64) * n_r + cr[hi].astype(np.int64)
            u_pack, inv = np.unique(packed, return_inverse=True)
            u_cc = u_pack // n_r
            u_cr = u_pack % n_r
            u_ok = cohort_groups.names[u_cc] == self.names[u_cr]
            def _canon_members(nm: str) -> set[str]:
                out_s: set[str] = set()
                for tok in nm.split(";"):
                    if tok.startswith("DECOY_"):
                        bar = tok.find("|")
                        if bar >= 0:
                            tok = tok[bar + 1 :]
                    out_s.add(tok)
                return out_s

            for j in np.flatnonzero(~u_ok).tolist():
                u_ok[j] = bool(_canon_members(str(cohort_groups.names[int(u_cc[j])])) & _canon_members(str(self.names[int(u_cr[j])])))
            ok[hi] = u_ok[inv]
        out[vi[ok]] = self.q[cr[ok]]
        return out

    def name_of(self, peptide: np.ndarray, decoy_rank: np.ndarray, otherwise: Sequence[str]) -> list[str]:
        """Name of the group of every (peptide, decoy rank); the entry of `otherwise` for a peptide without a group."""
        cell = self.cells(peptide, decoy_rank)
        if (cell >= 0).all():
            return self.names[cell].tolist()
        return [str(self.names[c]) if c >= 0 else o for c, o in zip(cell.tolist(), otherwise)]


def infer_protein_groups(
    pep_scores: np.ndarray,
    pep_decoy_rank: np.ndarray,
    pep_orig_ids: np.ndarray,
    pep_prot_offsets: np.ndarray,
    pep_prot_ids: np.ndarray,
    protein_names: list[str],
    n_decoys_per_target: int,
    n_threads: int = 1,
    pep_il_seqs: dict[int, str] | None = None,
    complete: bool = False,
) -> ProteinGroups:
    """Picked-protein parsimonious inference with exact Multi-Knockoff+ FDR (Savitski 2015 / The 2022).

    Each protein has 1 target instance (rank 0) and `m` decoy instances (ranks 1..m) made of the paired decoys of its
    peptides, so all of them have the same number of peptides of the same lengths. The score of an instance is the
    exact Laplace-Bayes log-Bayes-factor over theta ~ Beta(1, 1), with single-peptide error probabilities from an
    isotonic fit that is cross-fitted over five protein-disjoint folds, the same for the target and every decoy.
    Without enough peptides for that fit (20 targets and 20 decoys in every training part) the best peptide counts.
    `complete`: every listed peptide was searched, and what has no score was given up as hopeless. It then counts as a peptide
    of its proteins that kept silent, and among the peptides of which some share is right; else both would depend on how many
    were given up.
    """
    from . import _cupella_ext as ext

    m, k = float(n_decoys_per_target), n_decoys_per_target + 1
    nothing = ProteinGroups(pd.DataFrame(columns=list(PROTEIN_COLUMNS)), np.zeros(0, dtype=np.int32), np.empty(0, dtype=object), np.zeros(0), k)
    if pep_scores.size == 0:
        return nothing
    if not np.isfinite(pep_scores).all():
        raise ValueError("Protein groups need finite peptide scores")
    pep_prot_offsets = np.asarray(pep_prot_offsets, dtype=np.int64)
    pep_prot_ids = np.asarray(pep_prot_ids, dtype=np.int32)

    # Best score of every (peptide, decoy rank), sorted; peptides without a protein take no part.
    op, dr = np.asarray(pep_orig_ids, dtype=np.int64), np.asarray(pep_decoy_rank, dtype=np.int64)
    sc = np.asarray(pep_scores, dtype=np.float64)
    key = op * (max(n_decoys_per_target, int(dr.max())) + 2) + dr
    order = np.lexsort((-sc, key))
    first = np.concatenate(([True], key[order][1:] != key[order][:-1]))
    keep = order[first]
    keep = keep[pep_prot_offsets[op[keep]] < pep_prot_offsets[op[keep] + 1]]
    if keep.size == 0:
        return nothing
    op, dr, sc = op[keep], dr[keep].astype(np.int32), sc[keep]
    is_t = dr == 0
    seen = op[np.concatenate(([True], op[1:] != op[:-1]))]

    # Order and hash of the protein names; five folds by the hash of a peptide's first protein name.
    name_rank = np.empty(len(protein_names), dtype=np.int32)
    name_rank[sorted(range(len(protein_names)), key=protein_names.__getitem__)] = np.arange(len(protein_names), dtype=np.int32)
    name_hash = _splitmix64(ext.blake2b_64(protein_names))
    fold_of_protein = (name_hash % np.uint64(5)).astype(np.int32)
    fold_of_rank = np.empty_like(fold_of_protein)
    fold_of_rank[name_rank] = fold_of_protein
    n_prot = np.diff(pep_prot_offsets)[seen]
    start = np.cumsum(n_prot) - n_prot
    at = np.repeat(pep_prot_offsets[seen] - start, n_prot) + np.arange(int(n_prot.sum()))
    n_pep = int(pep_prot_offsets.size) - 1
    fold_of_peptide = np.zeros(n_pep, dtype=np.int32)
    fold_of_peptide[seen] = fold_of_rank[np.minimum.reduceat(name_rank[pep_prot_ids[at]], start)]

    # Probability that a peptide is in the sample, from the folds it is not in; the best of its target and decoys,
    # so that which proteins are needed does not depend on who won.
    weight = np.zeros(n_pep, dtype=np.float64)
    if n_decoys_per_target > 0:
        p_true = np.zeros(op.size, dtype=np.float64)
        for f in range(5):
            here = fold_of_peptide[op] == f
            if not here.any() or not _enough_to_calibrate(is_t[~here]):
                continue
            curve = _decoy_share(sc[~here], is_t[~here], n_decoys_per_target)
            if curve is None:
                continue
            share = np.interp(sc[~here][is_t[~here]], *curve)
            if float(np.sum(1.0 - np.clip((share / np.maximum(1e-12, 1.0 - share)) / m, 0.0, 1.0))) < 1.0:
                continue
            share = np.interp(sc[here], *curve)
            p_true[here] = 1.0 - np.clip((share / np.maximum(1e-12, 1.0 - share)) / m, 0.0, 1.0)
        np.maximum.at(weight, op, p_true)

    # Directed label-free 1-AA-neighbour sharing (zero new constants, strictly target-decoy exchangeable):
    # if observed peptide x is 1 amino-acid substitution away (in I/L-normalized space) from a higher-scoring
    # confident peptide y (label-free weight[y] >= 0.5 and best_sc[y] > best_sc[x]), x is equally well explained
    # by an unsearched modification of y, so union y's proteins into x's protein set before parsimony grouping.
    use_off, use_ids = pep_prot_offsets, pep_prot_ids
    if pep_il_seqs:
        best_sc = np.full(n_pep, -np.inf, dtype=np.float64)
        np.maximum.at(best_sc, op, sc)
        use_off, use_ids = ext.share_with_neighbours(
            pep_prot_offsets, pep_prot_ids, weight, best_sc, seen.astype(np.int32), [pep_il_seqs.get(x) or "" for x in seen.tolist()], n_threads,
        )
    searched = np.flatnonzero(pep_prot_offsets[1:] > pep_prot_offsets[:-1]) if complete else seen
    group_of, member, offset = ext.infer_protein_groups(use_off, use_ids, weight, name_hash, name_rank, searched.astype(np.int32))
    n_groups = offset.size - 1

    # Bayes factor of every peptide, from the folds of proteins its group is not in.
    fold_of_group = fold_of_protein[member[offset[:-1]]]
    fold = fold_of_group[group_of[op]]
    fold_searched = fold_of_group[group_of[searched]] if complete else None
    factor: np.ndarray | None = np.ones(op.size, dtype=np.float64) if n_decoys_per_target > 0 and n_groups >= 5 else None
    for f in range(5):
        here = fold == f
        if factor is None or not here.any():
            continue
        curve = _decoy_share(sc[~here], is_t[~here], n_decoys_per_target) if _enough_to_calibrate(is_t[~here]) else None
        if curve is None:
            factor = None
            continue
        n_there = float((fold_searched != f).sum()) if fold_searched is not None else float(is_t[~here].sum())
        if n_there < 1.0:
            factor = None
            continue
        n_dec_there = max(float((~is_t[~here]).sum()), (m * n_there) if complete else 0.0)
        lowest = 0.5 / max(1.0, n_dec_there)
        share = np.maximum(np.interp(sc[~here][is_t[~here]], *curve), lowest)
        n_true = float(np.sum(1.0 - np.clip((share / (1.0 - share)) / m, 1e-6, 1.0)))
        if n_true < 1.0:
            factor = None
            continue
        pi1 = float(np.clip(n_true / n_there, 1e-6, 0.99))
        share = np.maximum(np.interp(sc[here], *curve), lowest)
        error = np.clip((share / (1.0 - share)) / m, 1e-6, 1.0)
        factor[here] = ((1.0 - error) / error) * ((1.0 - pi1) / pi1)

    # Eight-point Gauss-Legendre quadrature of the marginal likelihood on (0, 1).
    x, w = roots_jacobi(8, 0.0, 0.0)
    group, rank, n_observed, n_razor, score = ext.protein_group_evidence(
        group_of, member, offset, weight, op.astype(np.int32), dr, sc, factor, n_decoys_per_target, 0.5 * (1.0 + x), w / np.sum(w), n_threads,
    )
    q, winner = multi_knockoff_qvalues(score, rank == 0, group.astype(np.int64), n_decoys_per_target)
    lead = [protein_names[p] for p in member[offset[:-1]].tolist()]
    named = [protein_names[p] for p in member.tolist()]
    name = [";".join(named[a:b]) for a, b in zip(offset[:-1].tolist(), offset[1:].tolist())]
    names = np.empty(n_groups * k, dtype=object)
    names[:] = [n if r == 0 else f"DECOY_{r}|{n}" for n in name for r in range(k)]
    cell = group.astype(np.int64) * k + rank
    q_of_cell = np.ones(n_groups * k, dtype=np.float64)
    q_of_cell[cell] = q
    order = np.lexsort((rank, group, -score, q))
    table = pd.DataFrame({
        "group_id": group.astype(np.int64),
        "protein_group": names[cell],
        "leading_protein": [lead[g] for g in group.tolist()],
        "is_target": rank == 0,
        "decoy_rank": rank.astype(np.int64),
        "score": score,
        "protein_q": q,
        "is_picked_winner": winner,
        "n_peptides": n_observed.astype(np.int64),
        "n_razor_peptides": n_razor.astype(np.int64),
    }).iloc[order].reset_index(drop=True)
    return ProteinGroups(table, group_of, names, q_of_cell, k)


def picked_protein_group_fdr(
    pep_scores: np.ndarray,
    pep_is_target: np.ndarray,
    pep_decoy_rank: np.ndarray,
    pep_orig_ids: np.ndarray,
    pep_prot_offsets: np.ndarray,
    pep_prot_ids: np.ndarray,
    protein_names: list[str],
    n_decoys_per_target: int,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], str]]:
    """`infer_protein_groups` with plain Python results: rows, and the group name of every (peptide, decoy rank)."""
    del pep_is_target    # rank 0 is the target
    g = infer_protein_groups(pep_scores, pep_decoy_rank, pep_orig_ids, pep_prot_offsets, pep_prot_ids, protein_names, n_decoys_per_target)
    known = np.flatnonzero(g.group_of >= 0).tolist()
    return g.table.to_dict("records"), {(p, r): str(g.names[int(g.group_of[p]) * g.n_ranks + r]) for p in known for r in range(g.n_ranks)}


def stratified_mk_qvalues(
    scores: np.ndarray,
    is_target: np.ndarray,
    group_ids: np.ndarray,
    n_decoys_per_target: int,
    strata: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pair-symmetric stratified Multi-Knockoff+ q-values controlling both every subgroup and global FDR."""
    if strata is None or scores.size == 0:
        return multi_knockoff_qvalues(scores, is_target, group_ids, n_decoys_per_target)
    u_st = np.unique(strata)
    if u_st.size <= 1:
        return multi_knockoff_qvalues(scores, is_target, group_ids, n_decoys_per_target)
    q_out = np.ones(scores.size, dtype=np.float64)
    w_out = np.zeros(scores.size, dtype=bool)
    for st in u_st.tolist():
        ms = strata == st
        qs, ws = multi_knockoff_qvalues(scores[ms], is_target[ms], group_ids[ms], n_decoys_per_target)
        q_out[ms] = qs
        w_out[ms] = ws
    return q_out, w_out


def stratified_collapse_and_fdr(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    entity_keys: np.ndarray,
    n_decoys_per_target: int,
    strata: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Entity-collapsed stratified Multi-Knockoff+ q-values across disjoint pair-symmetric strata."""
    if strata is None or scores.size == 0:
        return collapse_and_fdr(scores, is_target, pair_ids, entity_keys, n_decoys_per_target)
    u_st = np.unique(strata)
    if u_st.size <= 1:
        return collapse_and_fdr(scores, is_target, pair_ids, entity_keys, n_decoys_per_target)
    q_out = np.ones(scores.size, dtype=np.float64)
    bm_out = np.zeros(scores.size, dtype=bool)
    for st in u_st.tolist():
        ms = strata == st
        qs, bs = collapse_and_fdr(scores[ms], is_target[ms], pair_ids[ms], entity_keys[ms], n_decoys_per_target)
        q_out[ms] = qs
        bm_out[ms] = bs
    return q_out, bm_out



def marginal_subgroup_mk_qvalues(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    n_decoys_per_target: int,
    strata: np.ndarray | None,
) -> np.ndarray:
    """Zero-constant marginal per-bit subgroup Multi-Knockoff+ q-values across cleavage & modification axes."""
    q_out, _ = multi_knockoff_qvalues(scores, is_target, pair_ids, n_decoys_per_target)
    if strata is None or scores.size == 0:
        return q_out
    st = np.asarray(strata, dtype=np.int32)
    bits = int(np.bitwise_or.reduce(st)) & (~int(np.bitwise_and.reduce(st)))
    while bits != 0:
        lowbit = bits & -bits
        bits ^= lowbit
        has_bit = (st & lowbit) != 0
        for val in (False, True):
            ms = has_bit == val
            if bool(ms.any()):
                qs, _ = multi_knockoff_qvalues(scores[ms], is_target[ms], pair_ids[ms], n_decoys_per_target)
                q_out[ms] = np.maximum(q_out[ms], qs)
    # Also enforce exact joint strata so multi-modification intersections (e.g. Ox@M + Phospho) cannot hide inside marginals!
    u_st = np.unique(st)
    if u_st.size > 1:
        for sv in u_st.tolist():
            ms = st == sv
            if bool(ms.any()):
                qs, _ = multi_knockoff_qvalues(scores[ms], is_target[ms], pair_ids[ms], n_decoys_per_target)
                q_out[ms] = np.maximum(q_out[ms], qs)
    return q_out


def subgroup_calibrated_collapse_and_fdr(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    entity_keys: np.ndarray,
    n_decoys_per_target: int,
    strata: np.ndarray | None,
    cv_group_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-constant marginal per-axis subgroup Multi-Knockoff+ FDR (no score mutation)."""
    del cv_group_ids
    sc = np.asarray(scores, dtype=np.float64)
    q_out, bm = collapse_and_fdr(sc, is_target, pair_ids, entity_keys, n_decoys_per_target)
    if strata is None or sc.size == 0:
        return q_out, bm, sc
    st = np.asarray(strata, dtype=np.int32)
    bits = int(np.bitwise_or.reduce(st)) & (~int(np.bitwise_and.reduce(st)))
    while bits != 0:
        lowbit = bits & -bits
        bits ^= lowbit
        axis = ((st & lowbit) != 0).astype(np.int8)
        q_ax, _ = stratified_collapse_and_fdr(sc, is_target, pair_ids, entity_keys, n_decoys_per_target, axis)
        q_out = np.maximum(q_out, q_ax)
    if np.unique(st).size > 1:
        q_joint, _ = stratified_collapse_and_fdr(sc, is_target, pair_ids, entity_keys, n_decoys_per_target, st)
        q_out = np.maximum(q_out, q_joint)
    return q_out, bm, sc

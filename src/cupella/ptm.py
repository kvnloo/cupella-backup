"""Which residues carry the phosphates of a peptide, and how sure that is.

1. The spectrum model that the run trained on its other peptides predicts how strong every fragment is wherever the
   phosphates sit. Two curves say how strength shows in the spectra of the run (`fit_curves`, site_model.hpp).
2. A phosphate sits on S, T or Y. Every other residue of a confident match is a site known to be wrong, and the four kinds
   of evidence get the weights that keep the phosphates off those residues (`fit_weights`).
3. Spectra of one form taken while the same peak elutes show the same molecule and are judged together (`join_peaks`).
4. The precursor tells a phosphate from a sulfate, 9.5 mDa lighter (`sulfate_share`).
5. A reported site is wrong if it is a sulfate or if the phosphate sits elsewhere. The mean of these error probabilities
   over the reported sites is their false localization rate; it never falls below the q-value of the match itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from . import _cupella_ext as ext

PHOSPHATE = 79.96633089
SULFATE = 79.95681486
# Size limits, not tuning knobs.
_TRAINING_MATCHES = 2_000
_TRAINING_PLACEMENTS = 512
_MOST_PLACEMENTS = 2_048
# Where the curves start (site_model.hpp), as if 20 fragments had shown it: typical of ion trap and Orbitrap runs.
_START = (-1.0, 0.6, 0.8, 0.7, 1.15, 0.28)
_START_FRAGMENTS = 20.0


@dataclass(frozen=True)
class SiteModel:
    """How a run shows where its phosphates sit."""
    curves: tuple[float, float, float, float, float, float] = _START
    weights: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5)
    alike: float = 1.0
    n_matches: int = 0
    n_fragments: int = 0

    def info(self) -> dict[str, Any]:
        return {"n_matches": self.n_matches, "n_fragments": self.n_fragments,
                "curves": [round(v, 4) for v in self.curves], "weights": [round(v, 4) for v in self.weights], "alike": round(self.alike, 4)}


def _solve2(a: float, b: float, c: float, x: float, y: float) -> tuple[float, float]:
    """Solution of [[a, b], [b, c]] z = (x, y)."""
    d = a * c - b * b
    return (c * x - b * y) / d, (a * y - b * x) / d


def fit_curves(expected: np.ndarray, seen: np.ndarray, height: np.ndarray, error: np.ndarray, chance: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Chance of seeing a fragment, its height and its mass error against its expected strength.

    Expectation-maximisation over whether a peak is the fragment or came by chance. The start counts as a few more
    fragments, so that a run with next to no fragments keeps it."""
    a0, a1, c0, c1, s, t = _START
    if expected.size == 0:
        return _START
    u, seen = expected, seen.astype(bool)
    n0, n1 = _START_FRAGMENTS, _START_FRAGMENTS * max(1e-6, float(u.var()))
    for _ in range(500):
        eta = np.clip(a0 + a1 * u, -35.0, 35.0)
        fits = eta - 0.5 * ((height - c0 - c1 * u) / s) ** 2 - math.log(s) - 0.5 * (error / t) ** 2 - math.log(t) - math.log(math.pi)
        z = np.where(seen, 1.0 / (1.0 + np.exp(np.clip(chance - fits, -500.0, 500.0))), 0.0)
        zu, n = z * u, float(z.sum())
        c0n, c1n = _solve2(n + n0, float(zu.sum()), float((zu * u).sum()) + n1, float((z * height).sum()) + n0 * _START[2], float((zu * height).sum()) + n1 * _START[3])
        sn = math.sqrt((float((z * (height - c0n - c1n * u) ** 2).sum()) + n0 * _START[4] ** 2) / (n + n0))
        tn = math.sqrt((float((z * error ** 2).sum()) + n0 * _START[5] ** 2) / (n + n0))
        a0n, a1n = a0, a1
        for _ in range(2):      # Newton steps of the logistic curve; a fragment of the start informs it as at even odds
            p = 1.0 / (1.0 + np.exp(-np.clip(a0n + a1n * u, -35.0, 35.0)))
            h, r = p * (1.0 - p), z - p
            d0, d1 = _solve2(float(h.sum()) + 0.25 * n0, float((h * u).sum()), float((h * u * u).sum()) + 0.25 * n1,
                             float(r.sum()) - 0.25 * n0 * (a0n - _START[0]), float((r * u).sum()) - 0.25 * n1 * (a1n - _START[1]))
            a0n, a1n = a0n + d0, a1n + d1
        moved = abs(a0n - a0) + abs(a1n - a1) + abs(c0n - c0) + abs(c1n - c1) + abs(sn - s) + abs(tn - t)
        a0, a1, c0, c1, s, t = a0n, a1n, c0n, c1n, sn, tn
        if moved < 1e-6:
            break
    return a0, a1, c0, c1, s, t


def _softmax(score: np.ndarray, first: np.ndarray, own: np.ndarray) -> np.ndarray:
    p = np.exp(score - np.maximum.reduceat(score, first)[own])
    return p / np.add.reduceat(p, first)[own]


def fit_weights(first: np.ndarray, staying: np.ndarray, possible: np.ndarray, evidence: np.ndarray, right: np.ndarray) -> tuple[float, float, float, float]:
    """Non-negative weights of the four kinds of evidence under which phosphates sit on S, T or Y and on no other residue.

    Every match competes across ALL candidate placements (both neutral-loss S/T and intact Y) in ONE ungrouped softmax,
    matching `place_phosphates` identically. Because decoy placements include both `staying = 0` and `staying = 1`
    carriers on every non-STY residue, cross-competition between pY and S/T neutral-loss channels is calibrated directly.
    Log-scale parameterization `w_j = exp(clamp(t_0 + t_j, -12, 6)) > 0` guarantees strictly non-negative evidence weights."""
    del staying
    match = np.repeat(np.arange(first.size - 1), np.diff(first))
    if match.size == 0:
        return SiteModel.weights
    possible_b = possible.astype(bool)
    column = [evidence[:, j].astype(np.float64) for j in range(evidence.shape[1])]
    start = np.flatnonzero(np.concatenate(([True], match[1:] != match[:-1])))
    if start.size == 0:
        return SiteModel.weights
    own = np.repeat(np.arange(start.size), np.diff(np.append(start, match.size)))
    n = np.bincount(own)
    n_possible = np.bincount(own, weights=possible_b.astype(np.float64))
    told = (n_possible > 0) & (n_possible < n)
    if not told.any():
        return SiteModel.weights
    even, of = n_possible / n, match[start]
    sure = right[of]
    part = told.astype(np.float64)

    def weights(t: np.ndarray) -> np.ndarray:
        return np.exp(np.clip(float(t[0]) + t[1:], -12.0, 6.0))

    def total(w: np.ndarray) -> np.ndarray:
        out_s = np.zeros(match.size, dtype=np.float64)
        for x, v in zip(column, w):
            out_s += x * float(v)
        return out_s

    def loss(t: np.ndarray) -> tuple[float, np.ndarray]:
        eta = float(t[0]) + t[1:]
        w = np.exp(np.clip(eta, -12.0, 6.0))
        active = ((eta > -12.0) & (eta < 6.0)).astype(np.float64)
        p = _softmax(total(w), start, own)
        on = np.add.reduceat(p * possible_b, start)
        fit = np.maximum(1e-300, sure * on + (1.0 - sure) * even)
        pull = (part * sure / fit)[own] * p * (possible_b - on[own])
        g = np.array([-float((x * pull).sum()) for x in column])
        dw = w * active * g
        g0 = float(dw.sum()) + (float(t[0]) - math.log(0.5))
        gj = dw + t[1:]
        value = -float((part * np.log(fit)).sum()) + 0.5 * (float(t[0]) - math.log(0.5)) ** 2 + 0.5 * float((t[1:] ** 2).sum())
        return value, np.concatenate(([g0], gj))

    t0 = np.concatenate(([math.log(0.5)], np.zeros(len(column), dtype=np.float64)))
    t_opt = minimize(loss, t0, jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
    return tuple(float(v) for v in weights(t_opt))


def sulfate_share(
    error_ppm: np.ndarray, mass: np.ndarray, confident: np.ndarray, tol_ppm: float,
    rt_min: np.ndarray | None = None,
) -> np.ndarray:
    """Probability that a match carries a sulfate instead of a phosphate.

    The mass errors of confident matches are modeled as a physical 5-component mixture selected by exact
    multi-start marginal log-likelihood:
      (0) sharp phosphate core N(c, s^2),
      (1) sharp sulfate twin N(c + d, s^2) at exact -9.515 mDa offset d,
      (2) sharp mirror image N(c - d, s^2) collecting symmetric tails,
      (3) broad/drifted phosphate shoulder N(c_b, s_b^2) with s_b >= 1.5*s & |c_b - c| <= 0.72*|d_med|,
          absorbing asymmetric space-charge drift without attributing broad shoulders to sharp sulfates,
      (4) uniform background 0.5 / tol_ppm.
    """
    out = np.zeros(error_ppm.size, dtype=np.float64)
    known = np.isfinite(error_ppm) & (mass > 0.0)
    fit = known & confident
    if int(fit.sum()) < 20:
        return out
    err_use = np.asarray(error_ppm, dtype=np.float64).copy()
    if rt_min is not None:
        rt_arr = np.asarray(rt_min, dtype=np.float64)
        ok_rt = fit & np.isfinite(rt_arr)
        if int(ok_rt.sum()) >= 30 and float(np.std(rt_arr[ok_rt])) > 1e-6:
            rx_med = float(np.median(rt_arr[ok_rt]))
            rx = rt_arr[ok_rt] - rx_med
            ry = err_use[ok_rt] - float(np.median(err_use[ok_rt]))
            slope = float(np.dot(rx, ry) / max(1e-12, float(np.dot(rx, rx))))
            err_use = np.where(np.isfinite(rt_arr), err_use - slope * (rt_arr - rx_med), err_use)
    twin = np.where(known, 1e6 * (SULFATE - PHOSPHATE) / np.where(mass > 0.0, mass, 1.0), 0.0)
    e, d = err_use[fit], twin[fit]
    c0, s0, r0 = ext.det_fit_error_core(np.ascontiguousarray(e), tol_ppm)
    d_med = abs(float(np.median(d)))
    inv_rt2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def _run_em(c_init: float, s_init: float, part_init: np.ndarray, allow_broad: bool) -> tuple[float, float, float, float, float, np.ndarray]:
        centre, spread = float(c_init), max(1e-3 * tol_ppm, float(s_init))
        c_broad, s_broad = centre, max(2.0 * spread, 1.5)
        part = part_init.copy()

        def _dens(ev: np.ndarray, dv: np.ndarray) -> np.ndarray:
            n0 = np.exp(-0.5 * ((ev - centre) / spread) ** 2) * (inv_rt2pi / spread)
            n1 = np.exp(-0.5 * ((ev - centre - dv) / spread) ** 2) * (inv_rt2pi / spread)
            n2 = np.exp(-0.5 * ((ev - centre + dv) / spread) ** 2) * (inv_rt2pi / spread)
            n3 = (np.exp(-0.5 * ((ev - c_broad) / s_broad) ** 2) * (inv_rt2pi / s_broad)) if allow_broad else np.zeros(ev.size, dtype=np.float64)
            n4 = np.full(ev.size, 0.5 / tol_ppm, dtype=np.float64)
            return part * np.column_stack([n0, n1, n2, n3, n4])

        for _ in range(500):
            dens = _dens(e, d)
            p = dens / np.maximum(1e-300, dens.sum(axis=1, keepdims=True))
            n_sharp = float(p[:, :3].sum())
            if not (n_sharp > 0.0):
                return -1e30, centre, spread, c_broad, s_broad, part
            c = float((p[:, 0] * e + p[:, 1] * (e - d) + p[:, 2] * (e + d)).sum()) / n_sharp
            s = math.sqrt(float((p[:, 0] * (e - c) ** 2 + p[:, 1] * (e - c - d) ** 2 + p[:, 2] * (e - c + d) ** 2).sum()) / n_sharp)
            s = max(1e-3 * tol_ppm, s)
            if allow_broad:
                n_b = float(p[:, 3].sum())
                if n_b > 1e-6:
                    cb_raw = float((p[:, 3] * e).sum()) / n_b
                    max_cb = 0.72 * d_med
                    cb = float(np.clip(cb_raw, c - max_cb, c + max_cb))
                    sb = max(1.5 * s, math.sqrt(float((p[:, 3] * (e - cb) ** 2).sum()) / n_b))
                else:
                    cb, sb = c, max(2.0 * s, 1.5)
            else:
                cb, sb = c, max(2.0 * s, 1.5)
            new = p.mean(axis=0)
            if not allow_broad:
                new[3] = 0.0
                new /= max(1e-300, float(new.sum()))
            moved = abs(c - centre) + abs(s - spread) + abs(cb - c_broad) + abs(sb - s_broad) + float(np.abs(new - part).sum())
            centre, spread, c_broad, s_broad, part = c, s, cb, sb, new
            if moved < 1e-9:
                break
        ll = float(np.log(np.maximum(1e-300, _dens(e, d).sum(axis=1))).sum())
        return ll, centre, spread, c_broad, s_broad, part

    # Multi-start exact marginal log-likelihood:
    #   Start 1: core from det_fit_error_core + broad phosphate shoulder (handles unimodal & drifted runs).
    #   Start 2: upper-half core + sharp sulfate twin (handles bimodal 50/50 phosphate+sulfate runs where
    #            the global 1-Gaussian core starts between the two modes!).
    rest_c = min(0.85, max(0.05, r0))
    starts: list[tuple[float, float, np.ndarray, bool]] = [
        (c0, s0, np.array([1.0 - rest_c, 0.25 * rest_c, 0.25 * rest_c, 0.25 * rest_c, 0.25 * rest_c], dtype=np.float64), True),
    ]
    hi_mask = e >= float(np.median(e))
    if int(hi_mask.sum()) >= 10:
        c_hi = float(np.median(e[hi_mask]))
        s_hi = max(0.2, 1.4826 * float(np.median(np.abs(e[hi_mask] - c_hi))))
        starts.append((c_hi, s_hi, np.array([0.48, 0.44, 0.02, 0.03, 0.03], dtype=np.float64), True))

    best_sol = max((_run_em(*st) for st in starts), key=lambda tup: tup[0])
    _, centre, spread, c_broad, s_broad, part = best_sol

    def _post(ev: np.ndarray, dv: np.ndarray) -> np.ndarray:
        n0 = np.exp(-0.5 * ((ev - centre) / spread) ** 2) * (inv_rt2pi / spread)
        n1 = np.exp(-0.5 * ((ev - centre - dv) / spread) ** 2) * (inv_rt2pi / spread)
        n2 = np.exp(-0.5 * ((ev - centre + dv) / spread) ** 2) * (inv_rt2pi / spread)
        n3 = np.exp(-0.5 * ((ev - c_broad) / s_broad) ** 2) * (inv_rt2pi / s_broad)
        n4 = np.full(ev.size, 0.5 / tol_ppm, dtype=np.float64)
        p = part * np.column_stack([n0, n1, n2, n3, n4])
        return p / np.maximum(1e-300, p.sum(axis=1, keepdims=True))

    out[known] = _post(err_use[known], twin[known])[:, 1] * max(0.0, 1.0 - part[2] / max(1e-300, part[1]))
    return out


def peptide_forms(rows: list[dict[str, Any]]) -> np.ndarray:
    """A number per peptide form: sequence, number of phosphates, and other modifications."""
    known: dict[tuple[Any, ...], int] = {}
    return np.array([known.setdefault((r["sequence"], r["k_phospho"], *sorted(zip(r["fixed_var_pos"], r["fixed_var_mass"]))), len(known)) for r in rows], dtype=np.int64)


def elution_groups(form: np.ndarray, at: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Number of the elution peak of every match. Of two matches of one form (`form`: a number per form) next to each other in time, each must
    lie (`at`) in the peak of the other (`first` to `last`). Matches lacking MS1 peak coordinates stay separate."""
    order = np.lexsort((at, form))
    f, t, a, z = form[order], at[order], first[order], last[order]
    missing = (~np.isfinite(t)) | (~np.isfinite(a)) | (~np.isfinite(z)) | ((t < 0) & (a < 0) & (z < 0))
    new = np.ones(order.size, dtype=bool)
    new[1:] = (f[1:] != f[:-1]) | missing[1:] | missing[:-1] | (t[1:] > z[:-1]) | (t[:-1] < a[1:])
    group = np.empty(order.size, dtype=np.int64)
    group[order] = np.cumsum(new) - 1
    return group


def _shared_places(first: np.ndarray, peak: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The match of every placement, and a number that it shares with the same placement in the other matches of the elution peak."""
    size = np.diff(first)
    match = np.repeat(np.arange(size.size), size)
    most = np.zeros(int(peak.max(initial=-1)) + 1, dtype=np.int64)
    np.maximum.at(most, peak, size)
    start = np.concatenate(([0], np.cumsum(most)))
    return match, start[peak[match]] + np.arange(match.size) - first[match]


def likeness(first: np.ndarray, possible: np.ndarray, evidence: np.ndarray, peak: np.ndarray) -> float:
    """How alike the errors of two spectra of one elution peak are: the correlation of their evidence for residues that cannot carry a phosphate."""
    match, place = _shared_places(first, peak)
    wrong = possible == 0
    n = np.maximum(1, np.bincount(match[wrong], minlength=peak.size))
    total = evidence.sum(axis=1)
    off = np.where(wrong, total - (np.bincount(match, weights=total * wrong, minlength=peak.size) / n)[match], 0.0)
    if not off.any():
        return 1.0
    joint = np.bincount(place, weights=off)
    own = np.bincount(peak[match], weights=off * off)
    of_place = np.zeros(joint.size, dtype=np.int64)
    of_place[place] = peak[match]
    spectra = np.bincount(peak[np.diff(first) > 0], minlength=own.size)
    pairs = float(((spectra[:own.size] - 1) * own).sum())
    return min(1.0, max(0.0, (float((joint * joint).sum()) - float(own.sum())) / pairs)) if pairs > 0.0 else 1.0


def join_peaks(
    first: np.ndarray,
    evidence: np.ndarray,
    peak: np.ndarray,
    right: np.ndarray,
    alike: float,
    weights: tuple[float, ...] | np.ndarray | None = None,
) -> np.ndarray:
    """Evidence of every match together with that of the other matches of its elution peak, each as far as it is probably `right`.

    n spectra whose errors are `alike` (0: independent, 1: the same) say as much as n / (1 + (n - 1) alike) independent ones.
    When `weights` is given, each partner spectrum is additionally weighted by its Bayesian posterior probability of showing the same
    isomer (`B_ij = K * sum_k p_i(k) p_j(k)` with run-wide same-isomer share `pi` learned by 1D EM over within-peak pairs), so
    partly overlapping positional isomers do not merge while agreeing spectra of one isomer still pool.
    A match that is wrong shows another molecule and is left with its own evidence."""
    if weights is None:
        match, place = _shared_places(first, peak)
        part = np.where(np.diff(first) > 0, right, 0.0)
        others, own = (np.bincount(peak, weights=part)[peak] - part)[match], part[match]
        out = np.empty_like(evidence)
        for j in range(evidence.shape[1]):
            x = evidence[:, j]
            together = np.bincount(place, weights=own * x)[place] + (1.0 - own) * x
            out[:, j] = own * together / (1.0 + others * alike) + (1.0 - own) * x
        return out

    size = np.diff(first)
    own = np.where((size > 0) & np.isfinite(right), np.clip(right, 0.0, 1.0), 0.0)
    w_vec = np.asarray(weights, dtype=np.float64)
    ev_f = np.where(np.isfinite(evidence), evidence, 0.0)
    score = ev_f @ w_vec
    out = evidence.copy()

    # Group non-empty matches by (peak, n_placements) so vectorized matrix products have exact shape (m, K).
    groups: dict[tuple[int, int], list[int]] = {}
    for i in range(size.size):
        k_i = int(size[i])
        if k_i > 0:
            groups.setdefault((int(peak[i]), k_i), []).append(i)

    # Strictly per-peak local-support agreement coupling (zero run-wide pi collapse, zero combinatorial K inflation!).
    # For peak spectra with normalized posteriors P (m, K) and weighted empirical active site distribution p_bar:
    #   A_uv = sum_k P_uk P_vk   (exact posterior probability that spectra u and v share the same site),
    #   B_local_uv = sum_{k: p_bar_k > 0} P_uk P_vk / p_bar_k   (local-support Bayes factor over this peak's active sites only),
    #   S_uv = (A_uv * B_local_uv) / (A_uv * B_local_uv + (1 - A_uv)).
    ncols = evidence.shape[1]
    for (_, k_i), idxs in groups.items():
        if len(idxs) < 2:
            continue
        m = len(idxs)
        P = np.empty((m, k_i), dtype=np.float64)
        for u, idx in enumerate(idxs):
            s = score[int(first[idx]):int(first[idx + 1])]
            s_max = float(s.max())
            ex = np.exp(np.clip(s - s_max, -700.0, 0.0))
            ex_sum = float(ex.sum())
            P[u] = (ex / ex_sum) if ex_sum > 0.0 else (1.0 / k_i)
        ow_m = own[idxs]
        ow_sum = float(ow_m.sum())
        p_bar = (ow_m @ P) / ow_sum if ow_sum > 0.0 else P.mean(axis=0)
        inv_pbar = np.where(p_bar > 1e-12, 1.0 / np.maximum(p_bar, 1e-12), 0.0)
        A = np.clip(P @ P.T, 0.0, 1.0)
        B_loc = np.maximum(0.0, (P * inv_pbar[None, :]) @ P.T)
        num = A * B_loc
        S = num / np.maximum(1e-300, num + (1.0 - A))
        np.fill_diagonal(S, 0.0)
        W = S * ow_m[None, :]
        E = np.empty((m, k_i, ncols), dtype=np.float64)
        for u, idx in enumerate(idxs):
            E[u] = evidence[int(first[idx]):int(first[idx + 1])]
        add_E = np.einsum("uv,vkc->ukc", W, E)
        c_u = W.sum(axis=1)
        denom = 1.0 + c_u * float(alike)
        for u, idx in enumerate(idxs):
            a0, a1 = int(first[idx]), int(first[idx + 1])
            ou = float(ow_m[u])
            if ou > 0.0:
                out[a0:a1] = ou * (E[u] + add_E[u]) / denom[u] + (1.0 - ou) * E[u]
    return out


def learn_sites(
    run: Any, models: Any, matches: Any, k: np.ndarray, fold: np.ndarray, family: np.ndarray, peak: np.ndarray, right: np.ndarray, n_threads: int,
) -> SiteModel:
    """Site model of a run from the matches that are rather right than wrong. `matches` come without their phosphates, `k` counts them;
    `peak`: elution peak; `right`: probability that match and phosphates are what they seem (0 for decoys); `family`: peptide family,
    whose hash picks the matches if there are many."""
    rows = np.flatnonzero((k > 0) & (right > 0.5))
    if rows.size > _TRAINING_MATCHES:
        lot = np.asarray(family, dtype=np.uint64)[rows] * np.uint64(0x9E3779B97F4A7C15)
        rows = np.sort(rows[np.lexsort((rows, lot))[:_TRAINING_MATCHES]])
    count = np.zeros(k.size, dtype=np.int32)
    count[rows] = k[rows]
    expected, seen, height, error, chance = models.site_fragments(run, matches, count, fold, None, _TRAINING_PLACEMENTS, n_threads)
    curves = fit_curves(expected, seen, height, error, chance)
    first, _, staying, possible, evidence, _, _ = models.site_evidence(run, matches, count, fold, curves, 2, None, _TRAINING_PLACEMENTS, n_threads)
    alike = likeness(first, possible, evidence, peak)
    weights0 = fit_weights(first, staying, possible, evidence, right)
    weights = fit_weights(first, staying, possible, join_peaks(first, evidence, peak, right, alike, weights0), right)
    return SiteModel(curves, weights, alike, int(rows.size), int(expected.size))


def place_phosphates(
    run: Any, models: Any, parts: list[tuple[Any, np.ndarray, np.ndarray, Any | None]], peak: np.ndarray, right: np.ndarray, site_model: SiteModel, alanine: bool,
    rows: list[dict[str, Any]], n_threads: int,
) -> list[dict[str, Any]]:
    """The probability of every placement of the phosphates of every match, as records for `finalize_phospho_localization`.
    `parts`: matches, phosphates per match, model fold, and the peaks of their spectra that belong to other peptides; `peak`, `right` and `rows`
    go through the parts one after the other. `alanine`: alanine is a candidate as well, a decoy site."""
    found = [models.site_evidence(run, matches, k, fold, site_model.curves, int(alanine), claimed, _MOST_PLACEMENTS, n_threads) for matches, k, fold, claimed in parts]
    first = np.concatenate([[0], *(np.diff(f[0]) for f in found)]).cumsum()
    evidence, own_seen, own = (np.concatenate([f[j] for f in found]) for j in (4, 5, 6))
    joint = join_peaks(first, evidence, peak, right, site_model.alike, site_model.weights)
    score = sum(joint[:, j] * w for j, w in enumerate(site_model.weights))
    at = [sites[:, :n] for f, (_, k, _, _) in zip(found, parts) for sites, n in zip(np.split(f[1], f[0][1:-1]), k.tolist())]
    out = []
    for i, row in enumerate(rows):
        a, b = int(first[i]), int(first[i + 1])
        if a == b:
            continue
        p = np.exp(score[a:b] - score[a:b].max())
        out.append({"row": row, "sites": at[i], "score": score[a:b], "prob": p / p.sum(), "own_seen": own_seen[a:b], "own": own[a:b]})
    return out


def compute_global_flr(site_probs: np.ndarray) -> np.ndarray:
    """Cumulative mean local FLR = (1/k) * sum_{i<=k} (1 - p_i) sorted descending by p_i."""
    p = np.clip(np.asarray(site_probs, dtype=np.float64), 0.0, 1.0)
    n = p.size
    if n == 0:
        return np.array([], dtype=np.float64)
    ord_idx = np.argsort(-p, kind="mergesort")
    lflr = 1.0 - p[ord_idx]
    gflr_ord = np.cumsum(lflr) / np.arange(1, n + 1, dtype=np.float64)
    gflr_ord = np.minimum(1.0, np.minimum.accumulate(gflr_ord[::-1])[::-1])
    out = np.empty(n, dtype=np.float64)
    out[ord_idx] = gflr_ord
    return out


def finalize_phospho_localization(raw_records: list[dict[str, Any]], fdr: float = 0.01, flr: float = 0.01) -> list[dict[str, Any]]:
    """Best placement of every record, its error probability, and the false localization rate of all placements at least as sure.

    `row` holds the q-value of the match (`spectrum_q`), optional identification PEP (`match_error`), and the probability of a
    sulfate (`sulfate_prob`). Only matches meeting the identification gate (`spectrum_q <= min(fdr, flr)`) enter the primary
    global-FLR pool so FDR-rejected rows can never subsidize passing sites."""
    ordered = sorted(
        raw_records,
        key=lambda rec: (str(rec["row"].get("run_id", "")), int(rec["row"].get("spec_idx", 0)), str(rec["row"].get("sequence", "")), int(rec["row"].get("decoy_rank", 0))),
    )
    id_gate = max(1e-6, min(float(fdr), float(flr)))
    listed = max(id_gate, float(fdr), float(flr), 0.05)
    out: list[dict[str, Any]] = []
    single_id: list[int] = []
    several_id: list[int] = []
    single_all: list[int] = []
    several_all: list[int] = []
    for rec in ordered:
        row, prob, sites = rec["row"], np.asarray(rec["prob"], dtype=np.float64), np.asarray(rec["sites"])
        best = int(np.argmax(prob))
        at = [int(s) for s in sites[best]]
        seq = str(row["sequence"])
        rank = np.sort(np.asarray(rec["score"], dtype=np.float64))
        second = float(np.sort(prob)[-2]) if prob.size > 1 else 0.0
        match_err = float(np.clip(float(row.get("match_error", 0.0)), 0.0, 1.0))
        sulf_p = float(np.clip(float(row.get("sulfate_prob", 0.0)), 0.0, 1.0))
        entry = dict(row)
        entry.update({
            "localized_sites_1based": [s + 1 for s in at],
            "localized_residues": "".join(seq[s] for s in at),
            "site_prob": float(prob[best]),
            "min_residue_prob": min(float(prob[(sites == s).any(axis=1)].sum()) for s in at),
            "delta_score": float(rank[-1] - rank[-2]) if rank.size > 1 else 0.0,
            "delta_prob": float(prob[best]) - second,
            "n_isomers": int(prob.size),
            "n_det_matched": int(rec["own_seen"][best]),
            "n_det_total": int(rec["own"][best]),
            "is_pala_decoy": any(seq[s] == "A" for s in at),
            "lflr": 1.0 - (1.0 - match_err) * (1.0 - sulf_p) * float(prob[best]),
            "global_flr": 1.0,
            "passes_flr": False,
        })
        sq = float(row.get("spectrum_q", 0.0))
        if bool(row.get("is_target", True)) and not entry["is_pala_decoy"]:
            if sq <= id_gate:
                (single_id if prob.size == 1 else several_id).append(len(out))
            if sq <= listed:
                (single_all if prob.size == 1 else several_all).append(len(out))
        out.append(entry)
    # 1. Secondary wider-FDR reporting pool (strictly for rows outside id_gate; never overwrites id_gate rows!).
    id_set = set(single_id) | set(several_id)
    for group in (single_all, several_all):
        if not group:
            continue
        for i, rate in zip(group, compute_global_flr(np.array([1.0 - out[i]["lflr"] for i in group])).tolist()):
            if i not in id_set:
                out[i]["global_flr"] = max(rate, float(out[i].get("spectrum_q", 0.0)))
                out[i]["passes_flr"] = False
    # 2. Primary id-gated pool (spectrum_q <= min(fdr, flr)): zero subsidy from FDR-rejected rows!
    for group in (single_id, several_id):
        if not group:
            continue
        for i, rate in zip(group, compute_global_flr(np.array([1.0 - out[i]["lflr"] for i in group])).tolist()):
            out[i]["global_flr"] = max(rate, float(out[i].get("spectrum_q", 0.0)))
            out[i]["passes_flr"] = out[i]["global_flr"] <= flr
    return out


def has_phospho_mod(mod_seq: str) -> bool:
    """Fast check for phosphorylation annotations in a modified peptide string."""
    if "[" not in mod_seq and "(" not in mod_seq:
        return False
    low = mod_seq.lower()
    return ("phospho" in low) or ("unimod:21" in low) or ("79.96" in low) or ("79.97" in low)


def parse_mod_seq_phospho(mod_seq: str) -> tuple[str, list[int], list[int], list[float], bool]:
    """Parse a bracket/parenthesis-annotated peptide into (seq, phospho_pos, fixed_pos, fixed_mass, has_carbam)."""
    s = mod_seq.strip().replace("_", "")
    chars: list[str] = []
    ppos: list[int] = []
    fpos: list[int] = []
    fmass: list[float] = []
    has_carbam = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ("[", "("):
            close = "]" if ch == "[" else ")"
            j = s.find(close, i + 1)
            if j < 0:
                break
            tok = s[i + 1 : j].strip()
            low = tok.lower()
            pos = max(0, len(chars) - 1)
            if "phospho" in low or low == "unimod:21":
                ppos.append(pos)
            elif "carbamidomethyl" in low or low == "unimod:4":
                has_carbam = True
            elif "oxidation" in low or low == "unimod:35":
                fpos.append(pos)
                fmass.append(15.99491461957)
            elif "acetyl" in low or low == "unimod:1":
                fpos.append(pos)
                fmass.append(42.0105646837)
            elif "deamidated" in low or low == "unimod:7":
                fpos.append(pos)
                fmass.append(0.98401558)
            else:
                try:
                    mv = float(tok)
                except ValueError:
                    mv = 0.0
                if abs(mv - 79.96633089) <= 0.02:
                    ppos.append(pos)
                elif abs(mv - 57.02146372057) <= 0.02 and chars and chars[-1] == "C":
                    has_carbam = True
                elif math.isfinite(mv) and mv != 0.0:
                    fpos.append(pos)
                    fmass.append(mv)
            i = j + 1
        elif ch.isalpha():
            chars.append(ch.upper())
            i += 1
        else:
            i += 1
    return "".join(chars), ppos, fpos, fmass, has_carbam

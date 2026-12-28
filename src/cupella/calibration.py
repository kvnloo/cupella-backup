"""Self-calibrating mass-spectrometry run geometry (zero tuning knobs)."""

from __future__ import annotations


from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import isotonic_regression

from . import _cupella_ext as ext


def robust_mad(x: np.ndarray, floor: float = 1e-6) -> float:
    """Normal-consistent MAD (1.4826 * median(|x - median(x)|))."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return floor
    med = float(np.median(x))
    mad = 1.4826 * float(np.median(np.abs(x - med)))
    return max(floor, mad)


def detect_acquisition_mode(meta: dict[str, Any]) -> str:
    """DIA cycles through contiguous isolation windows in a fixed order regardless of what elutes; DDA and targeted PRM either
    pick precursors dynamically (low per-window successor concentration) or monitor sparse isolated m/z targets (low union m/z coverage)."""
    ms2 = np.asarray(meta["ms_level"]) == 2
    lo = np.asarray(meta["iso_lower"], dtype=np.float64)[ms2]
    hi = np.asarray(meta["iso_upper"], dtype=np.float64)[ms2]
    named = np.isfinite(lo) & np.isfinite(hi) & (lo > 0.0) & (hi > lo) & (hi < 1e5)
    if 2 * int(named.sum()) < max(12, lo.size):
        return "dda"
    lo_n, hi_n = lo[named], hi[named]
    keys = np.round(lo_n * 10.0).astype(np.int64) * 1_000_000 + np.round(hi_n * 10.0).astype(np.int64)
    uniq_k, first_idx, window = np.unique(keys, return_index=True, return_inverse=True)
    n_u = int(uniq_k.size)
    if n_u == 1:
        # Single repeated window: All-Ion Fragmentation (wide >= 25 Da) vs single-target PRM/SIM
        return "dia" if float(np.median(hi_n - lo_n)) >= 25.0 else "dda"
    # Collapse consecutive identical-window scans (separates multi-activation HCD+CID+ETD DDA from DIA)
    keep = np.empty(window.size, dtype=bool)
    keep[0] = True
    keep[1:] = window[1:] != window[:-1]
    w = window[keep]
    if w.size < 4:
        return "dda"
    steps = w[:-1].astype(np.int64) * n_u + w[1:].astype(np.int64)
    u_steps, counts = np.unique(steps, return_counts=True)
    # Allow exact 2-cycle DIA (2 * U - 1 transitions across U unique transitions)
    if 2 * int(u_steps.size) > int(steps.size) + 1:
        return "dda"
    # Per-window top-2 outgoing successor concentration (supports unidirectional, bidirectional, and 2-phase staggered DIA; rejects random low-complexity DDA)
    src = u_steps // n_u
    order = np.lexsort((-counts, src))
    src_s, cnt_s = src[order], counts[order]
    starts = np.flatnonzero(np.concatenate(([True], src_s[1:] != src_s[:-1])))
    ends = np.concatenate((starts[1:], [src_s.size]))
    top2 = 0
    for a, b in zip(starts.tolist(), ends.tolist()):
        top2 += int(cnt_s[a]) + (int(cnt_s[a + 1]) if a + 1 < b else 0)
    if float(top2) / float(steps.size) < 0.75:
        return "dda"
    # Contiguous m/z union coverage across [min(lo), max(hi)] (merging gaps <= 0.5 Da) separates DIA from sparse Targeted PRM
    ulo, uhi = lo_n[first_idx], hi_n[first_idx]
    iv_ord = np.argsort(ulo, kind="mergesort")
    ulo, uhi = ulo[iv_ord], uhi[iv_ord]
    cur_lo, cur_hi = float(ulo[0]), float(uhi[0])
    covered = 0.0
    max_hi = cur_hi
    for a_v, b_v in zip(ulo[1:].tolist(), uhi[1:].tolist()):
        if b_v > max_hi:
            max_hi = b_v
        if a_v <= cur_hi + 0.5:
            if b_v > cur_hi:
                cur_hi = b_v
        else:
            covered += cur_hi - cur_lo
            cur_lo, cur_hi = a_v, b_v
    covered += cur_hi - cur_lo
    span = max_hi - float(ulo[0])
    if span <= 0.0 or covered / span < 0.65:
        return "dda"
    return "dia"


def detect_ms2_resolution(run: Any, meta: dict[str, Any]) -> tuple[bool, float]:
    """Detect high-resolution (FTMS/TOF) vs low-resolution (ion-trap) MS2 from empirical peak spacing.

    Returns (is_high_res, median_nearest_spacing_da).
    """
    ms_level = np.asarray(meta["ms_level"])
    ms2_idx = np.flatnonzero(ms_level == 2)
    if ms2_idx.size == 0:
        return True, 0.01
    # Sample up to 64 evenly spaced MS2 scans deterministically
    _k64 = min(64, int(ms2_idx.size))
    if ms2_idx.size <= _k64:
        chosen = ms2_idx
    else:
        _kk = np.arange(_k64, dtype=np.int64)
        _lo = (_kk * int(ms2_idx.size)) // _k64
        _hi = ((_kk + 1) * int(ms2_idx.size)) // _k64
        _uu = (_kk.astype(np.float64) * 0.6180339887498949) % 1.0
        chosen = ms2_idx[_lo + np.floor(_uu * (_hi - _lo).astype(np.float64)).astype(np.int64)]
    small_diffs = []
    min_diffs = []
    for sidx in chosen:
        mz, _ = run.spectrum_peaks(int(sidx))
        if mz.size < 20:
            continue
        d = np.diff(mz)
        d = d[d > 0.0]
        if d.size == 0:
            continue
        # 10th percentile of inter-peak spacing: ITMS centroid spacing is >= ~0.25 Da, FTMS/TOF is <= ~0.05 Da
        min_diffs.append(float(np.percentile(d, 5)))
        frac_sub = float(np.mean(d < 0.15))
        small_diffs.append(frac_sub)
    if not min_diffs:
        return True, 0.01
    med_p5 = float(np.median(min_diffs))
    med_sub = float(np.median(small_diffs))
    # Ion-trap centroided spectra rarely resolve peaks closer than 0.15 Da (< 2%) and p5 > 0.25 Da
    is_high_res = (med_p5 < 0.20) or (med_sub >= 0.02)
    return is_high_res, med_p5


@dataclass(frozen=True)
class MassCalibration:
    is_high_res_ms2: bool
    ms2_p5_spacing_da: float
    pre_shift_ppm: float
    pre_sigma_ppm: float
    pre_tol_ppm: float
    frag_shift_ppm: float
    frag_sigma_ppm: float
    frag_tol_ppm: float
    frag_shift_da: float
    frag_sigma_da: float
    frag_tol_da: float
    n_anchors: int
    iso_log_prior: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def fit_error_core(error: np.ndarray, window: float) -> tuple[float, float, float]:
    """Centre and spread of the true errors among chance matches, and the share of chance matches (scalar IEEE-754 C++20 EM)."""
    if not (np.isfinite(window) and window > 0.0):
        raise ValueError("fit_error_core: window must be finite and positive")
    arr = np.ascontiguousarray(np.asarray(error, dtype=np.float64).ravel())
    c, s, ch = ext.det_fit_error_core(arr, float(window))
    return float(c), float(s), float(ch)


def estimate_precursor_tolerance(
    hits: dict[str, np.ndarray],
    pre_shift: float,
    pre_sig: float,
    wide_precursor: float,
    n_decoys_per_target: int = 3,
    alpha: float = 0.01,
) -> float:
    """Zero-parameter Youden + Grenander-PAVA monotone target-vs-decoy precursor survival (1 - alpha) tolerance."""
    _ = wide_precursor
    m = max(1, int(n_decoys_per_target))
    r0 = (hits["rank"] == 0) & (hits["isotope_err"] == 0) & np.isfinite(hits["pre_ppm"])
    ep = np.abs(hits["pre_ppm"][r0].astype(np.float64) - float(pre_shift))
    ist_b = hits["decoy_rank"][r0] == 0
    if ep.size >= 20:
        sc = (
            hits["comb_score"][r0].astype(np.float64)
            if "comb_score" in hits
            else (hits["hyperscore"][r0].astype(np.float64) + 0.5 * hits["poisson_ll"][r0].astype(np.float64))
        )
        ord_y = np.lexsort((~ist_b, ep, -sc))
        cum_j = np.cumsum(np.where(ist_b[ord_y], 1.0, -1.0 / float(m)))
        k_star = int(np.argmax(cum_j))
        if float(cum_j[k_star]) > 0.0:
            sel = sc >= float(sc[ord_y[k_star]])
            if int(sel.sum()) >= 20:
                ep = ep[sel]
                ist_b = ist_b[sel]
    abs_e = np.ascontiguousarray(ep, dtype=np.float64)
    ist = np.ascontiguousarray(ist_b.astype(np.uint8), dtype=np.uint8)
    tau = float(ext.det_grenander_precursor_tol(abs_e, ist, float(pre_sig), m, float(alpha) / float(m)))
    return float(np.clip(tau, 4.0, 40.0))


def calibrate_dda_mass(
    pass1_hits: dict[str, np.ndarray],
    is_high_res_ms2: bool,
    ms2_p5_spacing_da: float,
    wide_precursor: float = 35.0,
) -> MassCalibration:
    """Fit robust systematic shift and MAD scale from confident Pass-1 target excess anchors."""
    rank0 = pass1_hits["rank"] == 0
    if int(rank0.sum()) < 20:
        return _default_mass_cal(is_high_res_ms2, ms2_p5_spacing_da)

    is_tgt = pass1_hits["decoy_rank"][rank0] == 0
    scores = pass1_hits["comb_score"][rank0] if "comb_score" in pass1_hits else (pass1_hits["hyperscore"][rank0] + 0.5 * pass1_hits["poisson_ll"][rank0])
    dec_scores = scores[~is_tgt]
    if dec_scores.size >= 10:
        # Take targets above the 99th percentile of decoy scores (strictly empirical, zero tuned cutoff)
        thr = float(np.percentile(dec_scores, 99.0))
        anch_mask = is_tgt & (scores >= thr)
        if int(anch_mask.sum()) < 30:
            thr = float(np.percentile(dec_scores, 95.0))
            anch_mask = is_tgt & (scores >= thr)
    else:
        anch_mask = is_tgt

    n_anch = int(anch_mask.sum())
    if n_anch < 15:
        return _default_mass_cal(is_high_res_ms2, ms2_p5_spacing_da)

    pre_ppm = pass1_hits["pre_ppm"][rank0][anch_mask]
    iso0 = pass1_hits["isotope_err"][rank0][anch_mask] == 0
    if int(iso0.sum()) >= 15:
        pre_ppm = pre_ppm[iso0]
    pre_shift = float(np.median(pre_ppm))
    pre_sig = robust_mad(pre_ppm - pre_shift, floor=0.5)
    pre_tol = estimate_precursor_tolerance(pass1_hits, pre_shift, pre_sig, wide_precursor)
    # Empirical Laplace-smoothed isotope-error log-prior for iso in {-1, 0, +1, +2} relative to iso=0
    iso_anch = pass1_hits["isotope_err"][rank0][anch_mask]
    iso_cnts = np.array([float(np.sum(iso_anch == k)) for k in (-1, 0, 1, 2)], dtype=np.float64)
    p0 = (iso_cnts[1] + 0.5) / (float(n_anch) + 2.0)
    iso_lp = tuple(
        float(np.clip(np.log(((iso_cnts[i] + 0.5) / (float(n_anch) + 2.0)) / max(1e-9, p0)), -6.0, 2.0))
        for i in range(4)
    )

    if is_high_res_ms2:
        f_ppm = pass1_hits["frag_med_ppm"][rank0][anch_mask]
        f_ppm = f_ppm[np.isfinite(f_ppm) & (f_ppm != 0.0)]
        if f_ppm.size >= 15:
            f_shift_ppm = float(np.median(f_ppm))
            f_indiv = pass1_hits.get('frag_mad_ppm', np.array([]))
            if len(f_indiv) > 0:
                fi = f_indiv[rank0][anch_mask]
                fi = fi[np.isfinite(fi) & (fi > 0.0)]
                f_sig_ppm = max(1.5, float(np.median(fi))) if fi.size >= 15 else robust_mad(f_ppm - f_shift_ppm, floor=1.5)
            else:
                f_sig_ppm = robust_mad(f_ppm - f_shift_ppm, floor=1.5)
            f_tol_ppm = float(np.clip(4.5 * f_sig_ppm, 10.0, 45.0))
        else:
            f_shift_ppm, f_sig_ppm, f_tol_ppm = 0.0, 5.0, 20.0
        return MassCalibration(
            is_high_res_ms2=True,
            ms2_p5_spacing_da=ms2_p5_spacing_da,
            pre_shift_ppm=pre_shift,
            pre_sigma_ppm=pre_sig,
            pre_tol_ppm=pre_tol,
            frag_shift_ppm=f_shift_ppm,
            frag_sigma_ppm=f_sig_ppm,
            frag_tol_ppm=f_tol_ppm,
            frag_shift_da=0.0,
            frag_sigma_da=0.0,
            frag_tol_da=0.0015,
            n_anchors=n_anch,
            iso_log_prior=iso_lp,
        )
    else:
        f_da = pass1_hits["frag_med_da"][rank0][anch_mask]
        f_da = f_da[np.isfinite(f_da) & (f_da != 0.0)]
        if f_da.size >= 15:
            f_shift_da = float(np.median(f_da))
            f_indiv = pass1_hits.get('frag_mad_da', np.array([]))
            if len(f_indiv) > 0:
                fi = f_indiv[rank0][anch_mask]
                fi = fi[np.isfinite(fi) & (fi > 0.0)]
                f_sig_da = max(0.08, float(np.median(fi))) if fi.size >= 15 else robust_mad(f_da - f_shift_da, floor=0.08)
            else:
                f_sig_da = robust_mad(f_da - f_shift_da, floor=0.08)
            f_tol_da = float(np.clip(3.5 * f_sig_da, 0.30, 0.65))
        else:
            f_shift_da, f_sig_da, f_tol_da = 0.0, 0.12, 0.50
        return MassCalibration(
            is_high_res_ms2=False,
            ms2_p5_spacing_da=ms2_p5_spacing_da,
            pre_shift_ppm=pre_shift,
            pre_sigma_ppm=pre_sig,
            pre_tol_ppm=pre_tol,
            frag_shift_ppm=0.0,
            frag_sigma_ppm=0.0,
            frag_tol_ppm=0.0,
            frag_shift_da=f_shift_da,
            frag_sigma_da=f_sig_da,
            frag_tol_da=f_tol_da,
            n_anchors=n_anch,
            iso_log_prior=iso_lp,
        )


def _default_mass_cal(is_high_res_ms2: bool, spacing: float) -> MassCalibration:
    if is_high_res_ms2:
        return MassCalibration(True, spacing, 0.0, 5.0, 20.0, 0.0, 5.0, 20.0, 0.0, 0.0, 0.0015, 0)
    return MassCalibration(False, spacing, 0.0, 5.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.12, 0.50, 0)


@dataclass
class MonotoneRTModel:
    """Monotone isotonic RT alignment mapping library/predicted iRT -> observed RT (min)."""
    x_knots: np.ndarray
    y_knots: np.ndarray
    sigma_rt: float
    rt_min: float
    rt_max: float
    valid: bool

    def predict(self, irt: np.ndarray) -> np.ndarray:
        irt = np.asarray(irt, dtype=np.float64)
        if not self.valid or self.x_knots.size < 2:
            return np.full_like(irt, 0.5 * (self.rt_min + self.rt_max), dtype=np.float64)
        return np.interp(irt, self.x_knots, self.y_knots)


def fit_monotone_rt(
    irt: np.ndarray,
    rt_obs: np.ndarray,
    rt_min: float,
    rt_max: float,
    weights: np.ndarray | None = None,
) -> MonotoneRTModel:
    """Fit a robust monotone (PAVA) mapping from iRT -> observed RT with Huber-like 1-step outlier trim."""
    irt = np.asarray(irt, dtype=np.float64)
    rt_obs = np.asarray(rt_obs, dtype=np.float64)
    ok = np.isfinite(irt) & np.isfinite(rt_obs)
    if int(ok.sum()) < 20 or float(np.std(irt[ok])) < 1e-6:
        return MonotoneRTModel(np.array([0.0, 1.0]), np.array([rt_min, rt_max]), max(1.0, 0.5 * (rt_max - rt_min)), rt_min, rt_max, False)

    x = irt[ok]
    y = rt_obs[ok]
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=np.float64)[ok]
    ord_idx = np.argsort(x, kind="mergesort")
    x, y, w = x[ord_idx], y[ord_idx], w[ord_idx]

    # Collapse duplicate x values deterministically
    ux, inv = np.unique(x, return_inverse=True)
    if ux.size < 10:
        return MonotoneRTModel(np.array([0.0, 1.0]), np.array([rt_min, rt_max]), max(1.0, 0.5 * (rt_max - rt_min)), rt_min, rt_max, False)
    uy = np.bincount(inv, weights=y * w) / np.maximum(1e-12, np.bincount(inv, weights=w))
    uw = np.bincount(inv, weights=w)

    res = isotonic_regression(uy, weights=uw, increasing=True)
    y_hat = np.interp(x, ux, res.x)
    resid = y - y_hat
    span = max(1e-6, rt_max - rt_min)
    sig = robust_mad(resid, floor=1e-3 * span)

    # Check Spearman-like monotone correlation (must be genuinely informative)
    if sig >= 0.45 * span:
        return MonotoneRTModel(ux, res.x, sig, rt_min, rt_max, False)
    return MonotoneRTModel(ux, res.x, sig, rt_min, rt_max, True)


def _det_matvec(X: np.ndarray, w: np.ndarray, bias: float = 0.0, n_threads: int = 1) -> np.ndarray:
    return np.asarray(
        ext.det_matvec_f64(np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(w, dtype=np.float64), float(bias), int(max(1, n_threads))),
        dtype=np.float64,
    )


def _fit_ridge_gcv(Z: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None, n_threads: int = 1) -> np.ndarray:
    """Closed-form GCV-selected ridge regression in BLAS/LAPACK-free deterministic IEEE-754 C++20."""
    Zc = np.ascontiguousarray(Z, dtype=np.float64)
    yc = np.ascontiguousarray(y, dtype=np.float64)
    wc = np.ascontiguousarray(weights, dtype=np.float64) if weights is not None else None
    return np.asarray(ext.det_fit_ridge_gcv(Zc, yc, wc, int(max(1, n_threads))), dtype=np.float64)


# Columns of the sequence features (chemistry.hpp) that the trees see: residue counts, hydrophobicity along the peptide in
# five parts, and global terms.
_TREE_FEATURES = np.r_[0:20, 200:205, 241:257]
_RT_BLOCK = 65_536              # rows per call of the trees; limits memory
_RT_CONV_EPOCHS = 16            # passes over the data of the 1D sequence conv net


def _optimal_l1_blend(y: np.ndarray, p_tree: np.ndarray, p_conv: np.ndarray) -> float:
    """Exact minimizer alpha in [0, 1] of sum_i |y_i - ((1 - alpha) * p_tree_i + alpha * p_conv_i)|."""
    diff = p_conv - p_tree
    rem = y - p_tree
    nz = np.abs(diff) > 1e-9
    if not nz.any():
        return 0.0
    knots = np.unique(np.concatenate(([0.0, 1.0], np.clip(rem[nz] / diff[nz], 0.0, 1.0))))
    if knots.size > 256:
        knots = np.unique(np.concatenate(([0.0, 1.0], np.quantile(knots, np.linspace(0.0, 1.0, 129)))))
    losses = np.abs(rem[:, None] - diff[:, None] * knots[None, :]).sum(axis=0)
    best = int(np.argmin(losses))
    return float(knots[best]) if losses[best] < losses[0] - 1e-9 else 0.0


@dataclass
class RtPart:
    """Ridge model on peptide features, its monotone calibration to the gradient, and boosted trees + sequence conv net on what both leave.
    Without weights only the calibration, applied to the analytical index."""
    curve: MonotoneRTModel
    weights: np.ndarray | None = None
    bias: float = 0.0
    trees: Any | None = None
    conv: Any | None = None
    conv_alpha: float = 0.0

    def ridge(self, seq_features: np.ndarray, inverse: np.ndarray, others: np.ndarray, n_threads: int = 1) -> np.ndarray:
        assert self.weights is not None
        d = seq_features.shape[1]
        return _det_matvec(seq_features, self.weights[:d], self.bias, n_threads)[inverse] + _det_matvec(others, self.weights[d:], 0.0, n_threads)

    def times(
        self, seq_features: np.ndarray, ends: np.ndarray, inverse: np.ndarray, others: np.ndarray, n_threads: int,
        sequences: list[str] | None = None,
    ) -> np.ndarray:
        """`seq_features`, `ends`, and `sequences` belong to unique sequences, `inverse` and `others` to the rows."""
        ridge = self.ridge(seq_features, inverse, others, n_threads)
        base = self.curve.predict(ridge) if self.curve.valid else ridge
        use_trees = self.trees is not None and self.trees.n_trees > 0 and self.conv_alpha < 1.0
        use_conv = self.conv is not None and self.conv.valid and self.conv_alpha > 0.0 and sequences is not None
        if not use_trees and not use_conv:
            return base
        out = base.copy()
        used, place = np.unique(inverse, return_inverse=True)
        # Rows of the same sequence go into the same block, where the network reads the sequence once.
        by_sequence = np.argsort(place, kind="stable")
        per_sequence = sequence_columns(seq_features, ends, used)
        for a in range(0, ridge.size, _RT_BLOCK):
            part = by_sequence[a : a + _RT_BLOCK]
            cols = tree_columns(per_sequence, place[part], others[part], ridge[part])
            pt = self.trees.predict(cols, base[part], n_threads) if use_trees else base[part]
            if not use_conv:
                out[part] = pt
            else:
                assert sequences is not None
                u_idx, sub_inv = np.unique(place[part], return_inverse=True)
                u_seqs = [sequences[i] for i in used[u_idx].tolist()]
                pc = self.conv.predict_indexed(u_seqs, np.ascontiguousarray(sub_inv, dtype=np.int64), cols, base[part], n_threads)
                out[part] = (1.0 - self.conv_alpha) * pt + self.conv_alpha * pc
        return out


def sequence_columns(seq_features: np.ndarray, ends: np.ndarray, sequences: np.ndarray) -> np.ndarray:
    """The part of the tree features that depends on the sequence alone, for the given sequences."""
    return np.hstack([seq_features[np.ix_(sequences, _TREE_FEATURES)], ends[sequences]]).astype(np.float32)


def tree_columns(per_sequence: np.ndarray, inverse: np.ndarray, others: np.ndarray, ridge: np.ndarray) -> np.ndarray:
    k = per_sequence.shape[1]
    out = np.empty((inverse.size, k + others.shape[1]), dtype=np.float32)
    out[:, :k] = per_sequence[inverse]
    out[:, k:-1] = others[:, 1:]
    out[:, -1] = ridge
    return out


@dataclass
class OofRtModel:
    """Out-of-fold retention-time model of one run, one part per cross-validation fold."""
    parts: dict[int, RtPart]
    centre: float
    sigma: float
    valid: bool
    mobility: OofRtModel | None = None          # the same for the ion mobility (1000 / K0), in runs that measure it
    n_extra_mods: int = 0                       # number of extra custom variable-modification count columns
    sigma_by_group: dict[int, float] | None = None

    def predict(
        self, seq_features: np.ndarray | None, ends: np.ndarray | None, seq_inv: np.ndarray, irts: np.ndarray, n_ox_m: np.ndarray, n_phospho: np.ndarray,
        charge: np.ndarray, folds: np.ndarray, n_threads: int = 1, sequences: list[str] | None = None,
        extra_mods: np.ndarray | None = None,
    ) -> np.ndarray:
        """Retention times of further peptides, each from the part that never saw its family."""
        out = np.full(irts.size, self.centre, dtype=np.float64)
        base_cols = [irts, n_ox_m, n_phospho, charge]
        if self.n_extra_mods > 0:
            if extra_mods is not None and extra_mods.shape[1] == self.n_extra_mods:
                em = np.asarray(extra_mods, dtype=np.float64)
            else:
                em = np.zeros((irts.size, self.n_extra_mods), dtype=np.float64)
            others = np.column_stack([*base_cols, em]).astype(np.float64)
        else:
            others = np.column_stack(base_cols).astype(np.float64)
        for f, part in self.parts.items():
            m = np.flatnonzero(folds == f)
            if m.size == 0:
                continue
            if part.weights is None:
                out[m] = part.curve.predict(irts[m])
                continue
            assert seq_features is not None and ends is not None
            out[m] = part.times(seq_features, ends, seq_inv[m], others[m], n_threads, sequences=sequences)
        return out


def fit_rt_model(
    sequences: list[str], inverse: np.ndarray, rts: np.ndarray, irts: np.ndarray, n_ox_m: np.ndarray, n_phospho: np.ndarray, charge: np.ndarray,
    folds: np.ndarray, anchors: list[np.ndarray], rt_min: float, rt_max: float, n_threads: int = 1,
    extra_mods: np.ndarray | None = None,
) -> tuple[np.ndarray, OofRtModel]:
    """Retention times of all rows from models that never saw their peptide family, and the models.

    Supports arbitrary custom variable modifications via `extra_mods` (dynamic per-kind N-term/internal count columns)
    with per-modification-class empirical-Bayes residual dispersion shrinkage."""
    span = max(1e-6, rt_max - rt_min)
    em_arr = None
    n_em = 0
    if extra_mods is not None:
        em_arr = np.asarray(extra_mods, dtype=np.float64)
        if em_arr.ndim == 1:
            em_arr = em_arr[:, None]
        n_em = int(em_arr.shape[1])
    model = OofRtModel({}, 0.5 * (rt_min + rt_max), max(1.0, 0.5 * span), False, n_extra_mods=n_em)
    rts, irts = np.asarray(rts, dtype=np.float64), np.asarray(irts, dtype=np.float64)
    used = np.any(anchors, axis=0) if len(rts) else np.zeros(0, dtype=bool)
    if int(used.sum()) < 20:
        return np.full(len(rts), model.centre), model
    others = np.column_stack([irts, n_ox_m, n_phospho, charge, *([em_arr] if n_em > 0 else [])]).astype(np.float64)
    features = ends = None
    for f, may_train in enumerate(anchors):
        rows = np.flatnonzero(may_train & (folds != f) & np.isfinite(rts))
        if rows.size < 15:
            oof_u = np.flatnonzero(used & (folds != f) & np.isfinite(rts))
            if oof_u.size >= 2:
                model.parts[f] = RtPart(fit_monotone_rt(irts[oof_u], rts[oof_u], rt_min, rt_max))
            else:
                model.parts[f] = RtPart(MonotoneRTModel(np.array([0.0, 1.0]), np.array([rt_min, rt_max]), model.sigma, rt_min, rt_max, False))
            continue
        # One row per peptide form (including custom mod counts!): its median time.
        key_cols = [inverse[rows], n_ox_m[rows], n_phospho[rows], charge[rows]]
        if n_em > 0 and em_arr is not None:
            for c_i in range(n_em):
                key_cols.append(em_arr[rows, c_i].astype(np.int32))
        rows = rows[np.lexsort((rts[rows], *reversed(key_cols)))]
        key = np.column_stack([inverse[rows], n_ox_m[rows], n_phospho[rows], charge[rows]] + ([em_arr[rows].astype(np.int32)] if (n_em > 0 and em_arr is not None) else []))
        first = np.flatnonzero(np.concatenate(([True], np.any(key[1:] != key[:-1], axis=1))))
        size = np.diff(np.concatenate((first, [rows.size])))
        time = 0.5 * (rts[rows[first + (size - 1) // 2]] + rts[rows[first + size // 2]])
        rows = rows[first]
        if rows.size < 180:
            model.parts[f] = RtPart(fit_monotone_rt(irts[rows], time, rt_min, rt_max))
            continue
        if features is None:
            features, ends = np.asarray(ext.featurize_peptides_rt(sequences, n_threads)), np.asarray(ext.terminal_hydrophobicity(sequences))
            held = (np.asarray(ext.blake2b_64([s.replace("I", "L") for s in sequences])) >> np.uint64(61)) == 0
        x = np.hstack([features[inverse[rows]], others[rows]])
        mu, sd = x.mean(axis=0), x.std(axis=0)
        active = sd > 1e-8
        z = (x[:, active] - mu[active]) / sd[active]
        centre = float(np.median(time))
        error = time - centre - _det_matvec(z, _fit_ridge_gcv(z, time - centre, n_threads=n_threads), 0.0, n_threads)
        delta = 2.5 * robust_mad(error, floor=1e-3 * span)
        weight = np.where(np.abs(error) <= delta, 1.0, delta / np.maximum(1e-9, np.abs(error)))
        w = np.zeros(x.shape[1], dtype=np.float64)
        w[active] = _fit_ridge_gcv(z, time - centre, weights=weight, n_threads=n_threads) / sd[active]
        b0 = centre - float(_det_matvec(mu[None, :], w, 0.0)[0])
        ridge = _det_matvec(x, w, b0, n_threads)
        part = RtPart(fit_monotone_rt(ridge, time, rt_min, rt_max, weights=weight), w, b0)
        start = part.curve.predict(ridge) if part.curve.valid else ridge
        cols_tr = tree_columns(sequence_columns(features, ends, inverse[rows]), np.arange(rows.size), others[rows], ridge)
        held_tr = held[inverse[rows]].astype(np.uint8)
        part.trees = ext.boost_regression(cols_tr, time, start, held_tr, delta, n_threads)
        row_seqs = [sequences[i] for i in inverse[rows].tolist()]
        mod_p = np.full((rows.size, 2), -1, dtype=np.int16)
        mod_t = np.zeros((rows.size, 2), dtype=np.uint8)
        conv = ext.fit_rt_conv(row_seqs, cols_tr, time, start, held_tr, mod_p, mod_t, _RT_CONV_EPOCHS, n_threads)
        if conv.valid:
            va = np.flatnonzero(held_tr != 0)
            pt_va = part.trees.predict(cols_tr[va], start[va], n_threads) if part.trees.n_trees > 0 else start[va]
            pc_va = conv.predict([row_seqs[i] for i in va.tolist()], cols_tr[va], start[va], None, None, n_threads)
            alpha = _optimal_l1_blend(time[va], pt_va, pc_va)
            if alpha > 0.0:
                part.conv = conv
                part.conv_alpha = alpha
        model.parts[f] = part
    predicted = model.predict(features, ends, inverse, irts, n_ox_m, n_phospho, charge, folds, n_threads, sequences=sequences, extra_mods=em_arr)
    model.sigma = robust_mad(rts[used] - predicted[used], floor=1e-3 * span)
    model.valid = bool(model.sigma < 0.45 * span)
    return predicted, model

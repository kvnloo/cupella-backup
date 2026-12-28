"""Interference-robust MaxLFQ protein quantification and AnnData export."""

from __future__ import annotations

from collections import deque
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd


def _log2sumexp(vals: np.ndarray) -> float:
    """Overflow/underflow-safe log2(sum(2**vals)) for a non-empty finite 1D array."""
    m = float(np.max(vals))
    with np.errstate(under="ignore"):
        return m + float(np.log2(np.sum(np.power(2.0, vals - m))))


def maxlfq_rollup(log2_mat: np.ndarray) -> np.ndarray:
    """Exact MaxLFQ pairwise median log2-ratio least squares (Cox et al. MCP 2014).

    Parameters
    ----------
    log2_mat : (n_features, n_runs) float64 array
        Log2 precursor/peptide intensities; missing entries are NaN.

    Returns
    -------
    prof : (n_runs,) float64 array
        Estimated log2 protein abundance per run (NaN for runs with zero observed features).
        Each connected component is pinned to preserve the median/total raw intensity scale.
    """
    M = np.asarray(log2_mat, dtype=np.float64)
    if M.ndim != 2 or M.shape[1] == 0:
        return np.array([], dtype=np.float64)
    n_feat, n_runs = M.shape
    prof = np.full(n_runs, np.nan, dtype=np.float64)
    if n_feat == 0:
        return prof

    obs = np.isfinite(M)
    has_any = obs.any(axis=0)
    if not has_any.any():
        return prof

    # Build weighted pairwise graph of median log2 ratios r_ij = median_f(M[f, i] - M[f, j])
    adj: list[list[tuple[int, float, float]]] = [[] for _ in range(n_runs)]
    for i in range(n_runs):
        if not has_any[i]:
            continue
        for j in range(i + 1, n_runs):
            if not has_any[j]:
                continue
            both = obs[:, i] & obs[:, j]
            cnt = int(both.sum())
            if cnt == 0:
                continue
            diffs = M[both, i] - M[both, j]
            r_ij = float(np.median(diffs))
            # Weight by sqrt(cnt) so abundant overlap dominates cleanly without ignoring singletons
            w_ij = float(np.sqrt(cnt))
            adj[i].append((j, r_ij, w_ij))
            adj[j].append((i, -r_ij, w_ij))

    # Solve per connected component: min sum w_ij (x_i - x_j - r_ij)^2 with sum(x) pinned
    visited = np.zeros(n_runs, dtype=bool)
    for start in range(n_runs):
        if visited[start] or not has_any[start]:
            continue
        comp = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v, _, _ in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp.sort()
        k = len(comp)
        if k == 1:
            u = comp[0]
            prof[u] = _log2sumexp(M[obs[:, u], u])
            continue
        pos = {u: idx for idx, u in enumerate(comp)}
        L = np.zeros((k + 1, k), dtype=np.float64)
        rhs = np.zeros(k + 1, dtype=np.float64)
        for u in comp:
            iu = pos[u]
            for v, r_uv, w_uv in adj[u]:
                if v <= u:
                    continue
                iv = pos[v]
                L[iu, iu] += w_uv
                L[iv, iv] += w_uv
                L[iu, iv] -= w_uv
                L[iv, iu] -= w_uv
                rhs[iu] += w_uv * r_uv
                rhs[iv] -= w_uv * r_uv
        # Pin mean(x) = 0 cleanly via extra soft/exact constraint row
        L[k, :] = 1.0
        rhs[k] = 0.0
        x, _, _, _ = np.linalg.lstsq(L, rhs, rcond=None)
        # Preserve total raw intensity sum across runs in the component in log2 space
        comp_vals = np.concatenate([M[obs[:, u], u] for u in comp])
        shift = _log2sumexp(comp_vals) - _log2sumexp(x)
        for idx, u in enumerate(comp):
            prof[u] = float(x[idx] + shift)
    return prof


def _weighted_median_1d(vals: np.ndarray, weights: np.ndarray) -> float:
    """Exact deterministic weighted median matching C++20 wmedian_buf."""
    n = vals.size
    if n == 0:
        return float("nan")
    if n == 1:
        return float(vals[0])
    ord_i = np.argsort(vals, kind="mergesort")
    v = vals[ord_i]
    w = weights[ord_i]
    tot = float(np.sum(w))
    if not np.isfinite(tot) or tot <= 0.0:
        return float(np.median(v))
    half = 0.5 * tot
    cum = 0.0
    for i in range(n):
        cum += float(w[i])
        if cum >= half - 1e-12 * tot:
            if abs(cum - half) <= 1e-12 * tot and i + 1 < n:
                return 0.5 * (float(v[i]) + float(v[i + 1]))
            return float(v[i])
    return float(v[n - 1])


def _solve_pinned_laplacian(lap: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve connected Laplacian L x = rhs with exact sum(x) = 0 via (L + (1/k) 1 1^T) x = rhs."""
    k = rhs.size
    if k <= 1:
        return np.zeros(k, dtype=np.float64)
    A = lap + (1.0 / float(k))
    x = np.linalg.solve(A, rhs)
    x = x - float(np.mean(x))
    return x


def interference_weighted_precursor_quant(
    frag_areas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-run interference-robust precursor abundance from fragment-ion area matrix.

    Empirical-Bayes two-stage pairwise-ratio Laplacian estimator over connected run components:
    1. Median-normalized relative SNR weights w_snr = s^2 / (s^2 + delta^2) suppress trace noise slivers
       while staying invariant to global scaling and single-fragment interference spikes.
    2. Stage 1 fits pairwise weighted-median log2 ratios across shared fragments with a continuous
       missing-fragment Empirical-Bayes prior (precision gamma_miss * unshared_count) toward the
       hyperbolically saturated run intensity sum, preventing MNAR weak-bridge extrapolation explosions
       while keeping MAR dropout bias near zero.
    3. Stage 2 refines pairwise ratios with asymmetric Cauchy residual weights (1/(1+z^2) for z > 0,
       1/(1+0.5*z^2) for z <= 0) using a fixed residual-cleaned prior and degrees-of-freedom-weighted
       active-fragment scale pinning (zero singleton inflation, exact non-iterative solve).

    Parameters
    ----------
    frag_areas : (n_runs, n_frags) float64 array (0 = missing/absent)

    Returns
    -------
    prec_int : (n_runs,) float64 precursor intensity (NaN where absent)
    interf_score : (n_runs,) float64 median excess residual (0 = clean)
    """
    F = np.asarray(frag_areas, dtype=np.float64)
    n_runs, n_frags = F.shape
    prec_int = np.full(n_runs, np.nan, dtype=np.float64)
    interf = np.zeros(n_runs, dtype=np.float64)
    if n_runs == 0 or n_frags == 0:
        return prec_int, interf

    obs = np.isfinite(F) & (F > 0.0)
    if n_runs == 1:
        if obs[0].any():
            s = float(np.sum(F[0, obs[0]]))
            if s > 0.0:
                prec_int[0] = s
        return prec_int, interf

    delta = 0.01
    gamma_miss = 0.25
    c_neg = 0.50
    cap_mult = 4.0
    eta_clamp = 500.0
    u_sat_max = float(np.finfo(np.float64).max) / cap_mult

    # Preserve bit-exact parity with v0.3.0 on normal u and avoid cap_mult / u overflow on subnormals.
    def _sat_rel(u: float) -> float:
        return cap_mult if u > u_sat_max else (u * cap_mult) / (u + cap_mult)

    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.where(obs, np.log2(F), np.nan)

    row_sum = np.zeros(n_runs, dtype=np.float64)
    row_med = np.zeros(n_runs, dtype=np.float64)
    row_neff = np.zeros(n_runs, dtype=np.float64)
    w_snr = np.zeros((n_runs, n_frags), dtype=np.float64)

    for r in range(n_runs):
        m_r = obs[r]
        if not m_r.any():
            continue
        fv = F[r, m_r]
        row_sum[r] = float(np.sum(fv))
        rm = float(np.median(fv))
        row_med[r] = rm
        if rm > 0.0:
            with np.errstate(over="ignore"):
                s = fv / rm
            hi = s > delta
            w_r = np.empty_like(s)
            if hi.any():
                w_r[hi] = 1.0 / (1.0 + (delta / s[hi]) ** 2)
            lo = ~hi
            if lo.any():
                s_lo2 = s[lo] * s[lo]
                w_r[lo] = s_lo2 / (s_lo2 + delta * delta)
            w_snr[r, m_r] = w_r
            row_neff[r] = float(np.sum(w_r))

    # Connected components of runs sharing at least one observed fragment
    visited = np.zeros(n_runs, dtype=bool)
    for start in range(n_runs):
        if visited[start] or row_sum[start] <= 0.0:
            continue
        comp: list[int] = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in range(n_runs):
                if visited[v] or row_sum[v] <= 0.0:
                    continue
                if bool((obs[u] & obs[v]).any()):
                    visited[v] = True
                    q.append(v)
        comp.sort()
        k = len(comp)
        if k == 1:
            r0 = comp[0]
            prec_int[r0] = row_sum[r0]
            continue

        obs_c = obs[comp]
        deg_f = obs_c.sum(axis=0)
        act_f = np.flatnonzero(deg_f >= 2)
        nf = int(act_f.size)
        if nf == 0:
            for r0 in comp:
                prec_int[r0] = row_sum[r0]
            continue
        f_to_act = np.full(n_frags, -1, dtype=np.int64)
        f_to_act[act_f] = np.arange(nf, dtype=np.int64)

        # Stage-1 overflow-safe saturated run log2 scale prior
        log_prior = np.zeros(k, dtype=np.float64)
        with np.errstate(over="ignore"):
            for i, ri in enumerate(comp):
                rm = row_med[ri]
                s_sat_rel = 0.0
                for f in range(n_frags):
                    if obs[ri, f]:
                        s_sat_rel += _sat_rel(F[ri, f] / rm)
                log_prior[i] = float(np.log2(rm) + np.log2(max(s_sat_rel, 1e-300)))

        # Stage 1: Pairwise SNR-weighted median Laplacian
        lap = np.zeros((k, k), dtype=np.float64)
        rhs = np.zeros(k, dtype=np.float64)
        for i in range(k):
            ri = comp[i]
            for j in range(i + 1, k):
                rj = comp[j]
                both = obs[ri, act_f] & obs[rj, act_f]
                if not both.any():
                    continue
                fs = act_f[both]
                dv = L[ri, fs] - L[rj, fs]
                dw = w_snr[ri, fs] * w_snr[rj, fs]
                ws_pair = float(np.sum(dw))
                rij_raw = _weighted_median_1d(dv, dw)
                denom = max(1.0, max(row_neff[ri], row_neff[rj]))
                le = gamma_miss * max(0.0, denom - ws_pair)
                r_pr = log_prior[i] - log_prior[j]
                rij = ((ws_pair * rij_raw + le * r_pr) / (ws_pair + le)) if le > 0.0 else rij_raw
                wij = float(np.sqrt(ws_pair + le))
                lap[i, i] += wij
                lap[j, j] += wij
                lap[i, j] -= wij
                lap[j, i] -= wij
                rhs[i] += wij * rij
                rhs[j] -= wij * rij

        beta = _solve_pinned_laplacian(lap, rhs)
        alpha = np.zeros(nf, dtype=np.float64)
        for fi, f in enumerate(act_f.tolist()):
            vals_f = []
            wts_f = []
            for i, ri in enumerate(comp):
                if obs[ri, f]:
                    vals_f.append(float(L[ri, f] - beta[i]))
                    wts_f.append(float(w_snr[ri, f]))
            alpha[fi] = _weighted_median_1d(np.asarray(vals_f, dtype=np.float64), np.asarray(wts_f, dtype=np.float64))

        # Residual scale over entries with genuine residual degrees of freedom (deg_r >= 2, deg_f >= 2)
        deg_r = obs_c[:, act_f].sum(axis=1)
        res_dof = []
        for i, ri in enumerate(comp):
            if deg_r[i] < 2:
                continue
            for fi, f in enumerate(act_f.tolist()):
                if obs[ri, f]:
                    res_dof.append(abs(float(L[ri, f] - beta[i] - alpha[fi])))
        if res_dof:
            mad = float(np.median(np.asarray(res_dof, dtype=np.float64)))
            scale = max(0.25, 1.4826 * mad) if np.isfinite(mad) else 0.5
        else:
            scale = 0.5

        # Fixed interference-cleaned log2 run scale prior computed once from Stage-1 fit
        with np.errstate(over="ignore"):
            for i, ri in enumerate(comp):
                rm = row_med[ri]
                log2_rm = float(np.log2(rm))
                s_cln_rel = 0.0
                needs_log = False
                for f in range(n_frags):
                    if not obs[ri, f]:
                        continue
                    u = F[ri, f] / rm
                    fi = int(f_to_act[f])
                    if fi >= 0:
                        eta = float(beta[i] + alpha[fi])
                        d_eta = eta - log2_rm
                        if abs(d_eta) > eta_clamp:
                            needs_log = True
                        z = (float(L[ri, f]) - eta) / scale
                        wr = (1.0 / (1.0 + z * z)) if z > 0.0 else 1.0
                        eta_rel = float(np.exp2(np.clip(d_eta, -eta_clamp, eta_clamp)))
                        s_cln_rel += wr * u + (1.0 - wr) * eta_rel
                    else:
                        s_cln_rel += _sat_rel(u)
                # Route overflow and |eta - log2_rm| > eta_clamp to unclamped log2sumexp; keep NaN propagating.
                if math.isinf(s_cln_rel) or (needs_log and not math.isnan(s_cln_rel)):
                    # Unclamped log2-space summation avoids overflow and magic clamps across the full double range.
                    log_terms: list[float] = []
                    for f in range(n_frags):
                        if not obs[ri, f]:
                            continue
                        fi = int(f_to_act[f])
                        if fi >= 0:
                            eta = float(beta[i] + alpha[fi])
                            z = (float(L[ri, f]) - eta) / scale
                            wr = (1.0 / (1.0 + z * z)) if z > 0.0 else 1.0
                            if wr > 0.0:
                                log_terms.append(math.log2(wr) + (float(L[ri, f]) - log2_rm))
                            omw = 1.0 - wr
                            if omw > 0.0:
                                log_terms.append(math.log2(omw) + (eta - log2_rm))
                        else:
                            sr = _sat_rel(F[ri, f] / rm)
                            if sr > 0.0:
                                log_terms.append(math.log2(sr))
                    log2_floor = math.log2(1e-300)
                    log2_s = max(_log2sumexp(np.asarray(log_terms, dtype=np.float64)), log2_floor) if log_terms else log2_floor
                    log_prior[i] = float(log2_rm + log2_s)
                else:
                    log_prior[i] = float(log2_rm + np.log2(max(s_cln_rel, 1e-300)))

        # Stage 2: Asymmetric Cauchy residual-weighted pairwise Laplacian refinement
        lap.fill(0.0)
        rhs.fill(0.0)
        for i in range(k):
            ri = comp[i]
            for j in range(i + 1, k):
                rj = comp[j]
                ws = 0.0
                num = 0.0
                has_shared = False
                for fi, f in enumerate(act_f.tolist()):
                    if not (obs[ri, f] and obs[rj, f]):
                        continue
                    has_shared = True
                    zi = (float(L[ri, f]) - beta[i] - alpha[fi]) / scale
                    zj = (float(L[rj, f]) - beta[j] - alpha[fi]) / scale
                    wi = (1.0 / (1.0 + zi * zi) if zi > 0.0 else 1.0 / (1.0 + c_neg * zi * zi)) * w_snr[ri, f]
                    wj = (1.0 / (1.0 + zj * zj) if zj > 0.0 else 1.0 / (1.0 + c_neg * zj * zj)) * w_snr[rj, f]
                    wp = wi * wj
                    ws += wp
                    num += wp * (float(L[ri, f]) - float(L[rj, f]))
                if not has_shared:
                    continue
                denom = max(1.0, max(row_neff[ri], row_neff[rj]))
                gap = denom - ws
                le = (gamma_miss * gap) if gap > 0.0 else (math.nan if math.isnan(gap) else 0.0)
                r_pr = log_prior[i] - log_prior[j]
                if ws > 0.0:
                    rij = ((num + le * r_pr) / (ws + le)) if le > 0.0 else (num / ws)
                elif ws == 0.0 and le > 0.0:
                    rij = r_pr
                else:
                    rij = math.nan
                wij = float(np.sqrt(ws + le))
                lap[i, i] += wij
                lap[j, j] += wij
                lap[i, j] -= wij
                lap[j, i] -= wij
                rhs[i] += wij * rij
                rhs[j] -= wij * rij

        beta = _solve_pinned_laplacian(lap, rhs)
        for fi, f in enumerate(act_f.tolist()):
            ws = 0.0
            num = 0.0
            for i, ri in enumerate(comp):
                if not obs[ri, f]:
                    continue
                zi = (float(L[ri, f]) - beta[i] - alpha[fi]) / scale
                wi = (1.0 / (1.0 + zi * zi) if zi > 0.0 else 1.0 / (1.0 + c_neg * zi * zi)) * w_snr[ri, f]
                ws += wi
                num += wi * (float(L[ri, f]) - beta[i])
            if ws > 0.0:
                alpha[fi] = num / ws

        # Singleton-safe degrees-of-freedom-weighted active-fragment scale pinning
        am = float(np.max(alpha))
        c_sum = 0.0
        for fi, f in enumerate(act_f.tolist()):
            df = float(deg_f[f])
            uf = ((df - 1.0) / df) * (float(k) / float(k - 1))
            c_sum += uf * float(np.exp2(alpha[fi] - am))
        log2_c = am + float(np.log2(max(c_sum, 1e-300)))
        for i, ri in enumerate(comp):
            prec_int[ri] = float(np.exp2(log2_c + beta[i]))
            rv = [max(0.0, float(L[ri, f]) - beta[i] - alpha[fi]) for fi, f in enumerate(act_f.tolist()) if obs[ri, f]]
            if rv:
                interf[ri] = float(np.median(np.asarray(rv, dtype=np.float64)))
    return prec_int, interf


def _shortest_interval_mode_stats_1d(vals: np.ndarray) -> tuple[float, int, int, float]:
    """Zero-constant Rousseeuw-Leroy shortest-half (`k = n // 2 + 1`, 50% breakdown point) mode and dispersion statistics.

    Strictly antisymmetric (`mode(-x) == -mode(x)` to 0.0 ULP, dispersion even), scale-equivariant, and immune to
    any <50% tight shifted spike-in or protein-complex subpopulation while rejecting asymmetric shifted tails.
    Returns `(mode_log2, n, k, raw_width)` where `raw_width` is the shortest k-point interval width
    (or IQR when `k == n`). Returns `(nan, 0, 0, nan)` if empty or `x[-1] - x[0]` overflows float64.
    """
    raw = np.asarray(vals, dtype=np.float64)
    x = np.sort(raw[np.isfinite(raw)])
    n = int(x.size)
    if n == 0:
        return float("nan"), 0, 0, float("nan")
    with np.errstate(over="ignore", invalid="ignore"):
        span = float(x[-1] - x[0])
    if not math.isfinite(span):
        return float("nan"), 0, 0, float("nan")
    k = min(n, max(3, (n // 2) + 1))
    if k == n:
        med = 0.5 * float(x[(n - 1) // 2] + x[n // 2])
        iqr = max(float(x[(3 * n) // 4] - x[n // 4]), 1e-2 * span)
        return med, n, k, iqr
    widths = x[k - 1 :] - x[: n - k + 1]
    min_w = float(np.min(widths))
    ties = np.flatnonzero(widths <= min_w + 1e-12 * span)

    def _med_at(idx: int) -> float:
        return 0.5 * float(x[idx + (k - 1) // 2] + x[idx + k // 2])

    j_lo = int(ties[(ties.size - 1) // 2])
    j_hi = int(ties[ties.size // 2])
    mode_val = 0.5 * (_med_at(j_lo) + _med_at(j_hi))
    raw_w = max(min_w, 1e-2 * span)
    return mode_val, n, k, raw_w


def _shortest_interval_mode_and_weight_1d(vals: np.ndarray) -> tuple[float, float]:
    """Zero-constant Rousseeuw-Leroy shortest-half (k = n // 2 + 1) mode & support-weighted Fisher precision.

    Strictly antisymmetric (`mode(-x) == -mode(x)` and `weight(-x) == weight(x)` to 0.0 ULP).
    """
    mode_val, n, _, raw_w = _shortest_interval_mode_stats_1d(vals)
    if n == 0 or not (math.isfinite(mode_val) and math.isfinite(raw_w)):
        return float("nan"), 0.0
    eff_w = max(1e-3, raw_w)
    return mode_val, float(n) / (eff_w * eff_w)


def _shortest_interval_mode_1d(vals: np.ndarray) -> float:
    """Zero-constant Rousseeuw-Leroy shortest-half (k = n // 2 + 1) mode estimator (`mode(-x) == -mode(x)`)."""
    return _shortest_interval_mode_stats_1d(vals)[0]


def delayed_normalize_runs(prot_log2: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Pairwise shortest-interval-mode cross-run normalization with empirical-Bayes Fisher weights & Huber IRLS.

    Shrinks each edge's per-feature dispersion estimate toward the component's pooled dispersion using
    `df = max(0, k - 1)` degrees of freedom (preventing low-overlap `n = 1..3` edges from exploding in
    weight), orders connected components and edges canonically by column content bytes (0.0-ULP exact
    run-permutation invariance), and down-weights inconsistent cycle edges via symmetric-median MAD Huber IRLS.
    """
    if prot_log2.empty or prot_log2.shape[1] <= 1:
        return prot_log2.copy(), {c: 0.0 for c in prot_log2.columns}
    M = prot_log2.to_numpy(dtype=np.float64)
    n_runs = M.shape[1]
    obs = np.isfinite(M)
    adj: list[list[tuple[int, float, int, int, float]]] = [[] for _ in range(n_runs)]
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            both = obs[:, i] & obs[:, j]
            if not both.any():
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                diff = M[both, i] - M[both, j]
            r_ij, cnt, k_eff, raw_w = _shortest_interval_mode_stats_1d(diff)
            if not (math.isfinite(r_ij) and cnt > 0 and math.isfinite(raw_w)):
                continue
            adj[i].append((j, r_ij, cnt, k_eff, raw_w))
            adj[j].append((i, -r_ij, cnt, k_eff, raw_w))
    col_keys = [np.where(np.isnan(M[:, r]), np.nan, M[:, r] + 0.0).tobytes() for r in range(n_runs)]
    shifts = np.zeros(n_runs, dtype=np.float64)
    visited = np.zeros(n_runs, dtype=bool)
    for start in range(n_runs):
        if visited[start] or not adj[start]:
            continue
        comp = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v, _, _, _, _ in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp.sort(key=lambda u: (col_keys[u], u))
        k_c = len(comp)
        pos = {u: idx for idx, u in enumerate(comp)}
        edges: list[tuple[int, int, float, int, int, float]] = []
        for u in comp:
            iu = pos[u]
            for v, r_uv, cnt, k_eff, raw_w in adj[u]:
                iv = pos[v]
                if iv > iu:
                    edges.append((iu, iv, r_uv, cnt, k_eff, raw_w))
        if not edges:
            continue
        edges.sort(key=lambda e: (e[0], e[1]))
        m_e = len(edges)
        sig_hats = [raw_w * (float(cnt) / float(k_eff)) for _, _, _, cnt, k_eff, raw_w in edges]
        dense_sigs = [s for s, e in zip(sig_hats, edges) if e[4] >= 3 and s > 0.0 and math.isfinite(s)]
        if dense_sigs:
            ds_arr = np.sort(np.asarray(dense_sigs, dtype=np.float64))
            sig_pool = 0.5 * float(ds_arr[(ds_arr.size - 1) // 2] + ds_arr[ds_arr.size // 2])
        else:
            pos_sigs = [s for s in sig_hats if s > 0.0 and math.isfinite(s)]
            if pos_sigs:
                ps_arr = np.sort(np.asarray(pos_sigs, dtype=np.float64))
                sig_pool = 0.5 * float(ps_arr[(ps_arr.size - 1) // 2] + ps_arr[ps_arr.size // 2])
            else:
                sig_pool = 1.0
        s2_pool = sig_pool * sig_pool
        nu0 = 2.0
        w_raw = np.empty(m_e, dtype=np.float64)
        for idx_e, ((_, _, _, cnt, k_eff, _), s_hat) in enumerate(zip(edges, sig_hats)):
            df = float(max(0, k_eff - 1))
            s2_eb = (nu0 * s2_pool + df * s_hat * s_hat) / (nu0 + df)
            w_eff2 = max(1e-30, s2_eb * (float(k_eff) / float(cnt)) ** 2)
            w_raw[idx_e] = float(cnt) / w_eff2
        w_base = w_raw / max(1e-30, float(np.max(w_raw)))
        w_cur = w_base.copy()
        x = np.zeros(k_c, dtype=np.float64)
        n_irls = 12 if m_e > k_c - 1 else 1
        for _ in range(n_irls):
            A = np.zeros((m_e + 1, k_c), dtype=np.float64)
            rhs = np.zeros(m_e + 1, dtype=np.float64)
            for idx_e, (iu, iv, r_uv, _, _, _) in enumerate(edges):
                sw = math.sqrt(max(1e-18, float(w_cur[idx_e])))
                A[idx_e, iu] = sw
                A[idx_e, iv] = -sw
                rhs[idx_e] = sw * r_uv
            A[m_e, :] = 1.0
            rhs[m_e] = 0.0
            x, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
            if m_e <= k_c - 1:
                break
            res = np.array([abs((x[iu] - x[iv]) - r_uv) for iu, iv, r_uv, _, _, _ in edges], dtype=np.float64)
            ord_r = np.argsort(res, kind="stable")
            cum_w = np.cumsum(w_base[ord_r])
            half_w = 0.5 * float(cum_w[-1])
            i_lo = min(ord_r.size - 1, int(np.searchsorted(cum_w, half_w * (1.0 - 1e-12), side="left")))
            i_hi = min(ord_r.size - 1, int(np.searchsorted(cum_w, half_w * (1.0 + 1e-12), side="left")))
            med_r = 0.5 * float(res[ord_r[i_lo]] + res[ord_r[i_hi]])
            scale = max(1e-3 * max(1.0, sig_pool), 1.4826 * med_r)
            w_cur = w_base * np.minimum(1.0, scale / np.maximum(res, 1e-12))
        xs = np.sort(x)
        x -= 0.5 * float(xs[(k_c - 1) // 2] + xs[k_c // 2])
        for idx, u in enumerate(comp):
            shifts[u] = float(x[idx])
    out = pd.DataFrame(M - shifts[None, :], index=prot_log2.index, columns=prot_log2.columns)
    return out, {c: float(s) for c, s in zip(prot_log2.columns, shifts.tolist())}

def build_anndata(
    prot_log2: pd.DataFrame,
    prot_counts: pd.DataFrame,
    prot_var: pd.DataFrame,
    run_obs: pd.DataFrame,
) -> Any:
    """Construct an AnnData (runs x protein_groups) compatible with Isocline and Ventris."""
    import anndata as ad

    # Align indices: obs = runs, var = protein_groups
    runs = list(prot_log2.columns)
    prots = list(prot_log2.index)
    X_log2 = prot_log2.T.to_numpy(dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        X_raw = np.where(np.isfinite(X_log2), np.power(2.0, X_log2), 0.0).astype(np.float32)
    X_cnt = prot_counts.reindex(index=prots, columns=runs).fillna(0).T.to_numpy(dtype=np.int32)
    X_det = np.isfinite(X_log2).astype(np.uint8)
    # Map TMT channel columns (e.g. 'run__126' or single-run '126') back to their parent run metadata
    # strictly for recognized TMT channel labels so unknown run columns are never misattributed.
    _tmt_channel_names = frozenset({
        "126", "127N", "127C", "128N", "128C", "129N", "129C", "130N", "130C",
        "131", "131N", "131C", "132N", "132C", "133N", "133C", "134N", "134C", "135N",
    })
    if len(runs) > 0 and len(run_obs) > 0 and not all(r in run_obs.index for r in runs):
        src_runs: list[str] = []
        tmt_chs: list[str] = []
        mapped_any = False
        idx_set = set(run_obs.index.astype(str))
        single_rid = str(run_obs.index[0]) if len(run_obs) == 1 else None
        for r in runs:
            rs = str(r)
            if rs in idx_set:
                src_runs.append(rs)
                tmt_chs.append("")
            elif "__" in rs:
                base_r, ch_r = rs.rsplit("__", 1)
                if base_r in idx_set and ch_r in _tmt_channel_names:
                    src_runs.append(base_r)
                    tmt_chs.append(ch_r)
                    mapped_any = True
                else:
                    src_runs.append(rs)
                    tmt_chs.append("")
            elif single_rid is not None and rs in _tmt_channel_names:
                src_runs.append(single_rid)
                tmt_chs.append(rs)
                mapped_any = True
            else:
                src_runs.append(rs)
                tmt_chs.append("")
        if mapped_any:
            obs = run_obs.reindex(src_runs).copy()
            obs.index = pd.Index([str(r) for r in runs], name=run_obs.index.name or "run_id")
            obs["source_run_id"] = src_runs
            obs["tmt_channel"] = tmt_chs
        else:
            obs = run_obs.reindex(runs).copy()
            obs.index = obs.index.astype(str)
    else:
        obs = run_obs.reindex(runs).copy()
        obs.index = obs.index.astype(str)
    var = prot_var.reindex(prots).copy()
    var.index = var.index.astype(str)

    # Sanitize object columns containing NaN + bool (or NaN + str) so AnnData.write_h5ad never fails.
    for _df in (obs, var):
        for _col in list(_df.columns):
            _s = _df[_col]
            if _s.dtype == object:
                _non_null = [v for v in _s.tolist() if v is not None and not (isinstance(v, float) and np.isnan(v))]
                if _non_null and all(isinstance(v, (bool, np.bool_)) for v in _non_null):
                    _df[_col] = pd.array(
                        [pd.NA if (v is None or (isinstance(v, float) and np.isnan(v))) else bool(v) for v in _s.tolist()],
                        dtype="boolean",
                    )
                elif any(v is None or (isinstance(v, float) and np.isnan(v)) for v in _s.tolist()):
                    _df[_col] = _s.fillna("").astype(str)
    adata = ad.AnnData(
        X=X_log2,
        obs=obs,
        var=var,
        layers={
            "raw_intensity": X_raw,
            "precursor_count": X_cnt,
            "is_detected": X_det,
        },
    )
    return adata

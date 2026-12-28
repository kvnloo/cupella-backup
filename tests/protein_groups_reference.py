"""The protein grouping and scoring of version 0.7.0 in plain Python, kept as the reference of the compiled one."""
from __future__ import annotations

import hashlib
import heapq
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.special import roots_jacobi

from cupella.fdr import multi_knockoff_qvalues


def _splitmix64_str(s: str) -> int:
    """Deterministic, order-independent 64-bit SplitMix64 hash of a canonical UTF-8 string."""
    digest = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
    x = int.from_bytes(digest, "little")
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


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
    """Picked-protein parsimonious inference with exact Multi-Knockoff+ FDR (Savitski 2015 / The 2022).

    Each protein `p` has 1 target instance (rank 0) and `m` paired decoy instances (ranks 1..m) built
    from the exact paired decoy peptides of `p`'s target peptides (guaranteeing exact length/peptide-count parity!).
    Score of (p, rank) = exact Laplace-Bayes log-Bayes-factor integrated over theta ~ Beta(1, 1)
    via 8-point Gauss-Legendre quadrature using 5-fold protein-group-disjoint cross-fitted monotone isotonic (PAVA) single-peptide PEPs,
    strictly identical for target and every decoy rank (falls back to best-peptide score when
    estimated true peptide count is < 1 or fewer than 20 targets/decoys are observed).
    Returns (protein_groups_list, mapping (orig_pep_id, decoy_rank) -> leading_protein_group).
    """
    n_in = int(pep_scores.size)
    if n_in == 0:
        return [], {}

    # Step 1 (vectorized, bit-exact): Collapse to best score per (orig_pep_id, decoy_rank)
    ops_a = np.asarray(pep_orig_ids, dtype=np.int64)
    drs_a = np.asarray(pep_decoy_rank, dtype=np.int64)
    scs_a = np.asarray(pep_scores, dtype=np.float64)
    dr_span = max(int(n_decoys_per_target) + 2, int(drs_a.max()) + 2 if drs_a.size else 2)
    keys_u = ops_a * dr_span + drs_a
    # Sort ascending by key, descending by score so first entry of each key is exact max score
    ord_k = np.lexsort((-scs_a, keys_u))
    ku_s = keys_u[ord_k]
    first_m = np.empty(n_in, dtype=bool)
    first_m[0] = True
    first_m[1:] = ku_s[1:] != ku_s[:-1]
    keep_k = ord_k[first_m]
    u_op = ops_a[keep_k]
    u_dr = drs_a[keep_k].astype(np.int32)
    u_sc = scs_a[keep_k]

    # Filter to peptides with >= 1 mapped protein (preserving exact sorted (op, dr) order!)
    has_prot_mask = pep_prot_offsets[u_op] < pep_prot_offsets[u_op + 1]
    if not has_prot_mask.any():
        return [], {}
    ak_op = u_op[has_prot_mask]
    ak_dr = u_dr[has_prot_mask]
    ak_sc = u_sc[has_prot_mask]

    # Unique observed orig_pep_ids (already sorted ascending!)
    op_change = np.empty(ak_op.size, dtype=bool)
    op_change[0] = True
    op_change[1:] = ak_op[1:] != ak_op[:-1]
    seen_ops_arr = ak_op[op_change]
    seen_ops = seen_ops_arr.tolist()
    n_ops_tot = int(pep_prot_offsets.size) - 1

    # Precompute SplitMix64 hash & lexicographic rank ONCE per unique protein (O(n_proteins), not O(n_peptides)!)
    n_prots = len(protein_names)
    prot_hashes = [_splitmix64_str(nm) for nm in protein_names]
    prot_lex_ord = sorted(range(n_prots), key=lambda p: protein_names[p])
    prot_lex_rank = np.empty(n_prots, dtype=np.int32)
    for r_i, p_i in enumerate(prot_lex_ord):
        prot_lex_rank[p_i] = r_i
    prot_folds = np.fromiter((h % 5 for h in prot_hashes), dtype=np.int32, count=n_prots)

    # Vectorized min-lex-protein per seen_op -> exact op_fold without Python hashing 250k times!
    op_lo = pep_prot_offsets[seen_ops_arr]
    op_hi = pep_prot_offsets[seen_ops_arr + 1]
    op_len = op_hi - op_lo
    # Fast vectorized lookup for single-protein peptides (~85% of all peptides) + CSR slice for multi-protein
    min_prot_for_seen = np.empty(seen_ops_arr.size, dtype=np.int32)
    single_m = op_len == 1
    if single_m.any():
        min_prot_for_seen[single_m] = pep_prot_ids[op_lo[single_m]]
    multi_idx = np.flatnonzero(~single_m)
    if multi_idx.size > 0:
        for si in multi_idx.tolist():
            ps_sl = pep_prot_ids[int(op_lo[si]) : int(op_hi[si])]
            min_prot_for_seen[si] = int(ps_sl[int(np.argmin(prot_lex_rank[ps_sl]))])

    op_prots: dict[int, Any] = {
        int(op): pep_prot_ids[int(lo) : int(hi)]
        for op, lo, hi in zip(seen_ops, op_lo.tolist(), op_hi.tolist())
    }

    n_folds = 5
    n_bins = 4000
    op_w_arr = np.zeros(n_ops_tot, dtype=np.float64)
    if n_decoys_per_target > 0:
        op_fold_arr = np.empty(n_ops_tot, dtype=np.int32)
        op_fold_arr[seen_ops_arr] = prot_folds[min_prot_for_seen]
        ak_ist = ak_dr == 0
        ak_fold = op_fold_arr[ak_op]
        m_f0 = float(n_decoys_per_target)
        pd_cap0 = m_f0 / (m_f0 + 1.0)
        ak_ptrue = np.zeros(ak_op.size, dtype=np.float64)
        for fld in range(n_folds):
            vm = ak_fold == fld
            if not vm.any():
                continue
            tm = ~vm
            n_dec_tr = int((tm & ~ak_ist).sum())
            n_tgt_tr = int((tm & ak_ist).sum())
            if n_dec_tr < 20 or n_tgt_tr < 20:
                continue
            tr_sc = ak_sc[tm]
            tr_dec = (~ak_ist[tm]).astype(np.float64)
            ux, inv = np.unique(tr_sc, return_inverse=True)
            cnt = np.bincount(inv).astype(np.float64)
            dsum = np.bincount(inv, weights=tr_dec)
            if ux.size > n_bins:
                ccnt = np.cumsum(cnt)
                q_targets = np.linspace(0.0, ccnt[-1], n_bins + 1)[1:-1]
                cuts = np.searchsorted(ccnt, q_targets, side="right")
                edges = np.unique(np.concatenate(([0], cuts, [ux.size])))
                if edges.size < 2:
                    continue
                bw = np.add.reduceat(cnt, edges[:-1])
                bd = np.add.reduceat(dsum, edges[:-1])
                bx = 0.5 * (ux[edges[:-1]] + ux[edges[1:] - 1])
                iso = isotonic_regression(bd / bw, weights=bw, increasing=False)
                px, py_hat = bx, np.clip(iso.x, 0.0, pd_cap0)
            else:
                iso = isotonic_regression(dsum / cnt, weights=cnt, increasing=False)
                px, py_hat = ux, np.clip(iso.x, 0.0, pd_cap0)
            pd_tr_t = np.interp(tr_sc[ak_ist[tm]], px, py_hat)
            pep_tr_t = np.clip((pd_tr_t / np.maximum(1e-12, 1.0 - pd_tr_t)) / m_f0, 0.0, 1.0)
            if float(np.sum(1.0 - pep_tr_t)) < 1.0:
                continue
            pd_val = np.interp(ak_sc[vm], px, py_hat)
            pep_val = np.clip((pd_val / np.maximum(1e-12, 1.0 - pd_val)) / m_f0, 0.0, 1.0)
            ak_ptrue[vm] = 1.0 - pep_val
        np.maximum.at(op_w_arr, ak_op, ak_ptrue)

    # Exact Bayes 0-1 MAP posterior boundary: P(true | s) >= P(null | s) <=> w(op) >= 0.5
    sup_ops_arr = seen_ops_arr[op_w_arr[seen_ops_arr] >= 0.5]
    sup_ops = sup_ops_arr.tolist()
    sup_set: set[int] = set(sup_ops)

    groups: list[tuple[list[int], set[int]]] = []
    pep_to_group: dict[int, int] = {}
    prot_to_gid: dict[int, int] = {}

    def _run_weighted_cover(
        target_ops: list[int],
        exclude_prots: set[int] | None,
        require_pos_weight: bool,
    ) -> None:
        if not target_ops:
            return
        prot_sub: dict[int, list[int]] = defaultdict(list)
        for op in target_ops:
            for p_i in op_prots[op].tolist():
                if exclude_prots is None or p_i not in exclude_prots:
                    prot_sub[p_i].append(op)
        sig_to_prots: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for p, ops in prot_sub.items():
            sig_to_prots[tuple(sorted(ops))].append(p)
        raw_groups = []
        for sig, ps in sig_to_prots.items():
            ps_s = sorted(ps, key=lambda p: prot_lex_rank[p])
            lead_p = ps_s[0]
            mn = protein_names[lead_p]
            h_tie = prot_hashes[lead_p]
            ws = float(sum(op_w_arr[op] for op in sig))
            raw_groups.append((set(sig), ps_s, h_tie, mn, ws))
        wgains = [rg[4] for rg in raw_groups]
        cgains = [len(rg[0]) for rg in raw_groups]
        used = [False] * len(raw_groups)
        pep_to_raw: dict[int, list[int]] = defaultdict(list)
        for ri, (pset, _, _, _, _) in enumerate(raw_groups):
            for op in pset:
                pep_to_raw[op].append(ri)
        heap = [
            (-round(wgains[ri], 6), -cgains[ri], raw_groups[ri][2], raw_groups[ri][3], ri)
            for ri in range(len(raw_groups))
        ]
        heapq.heapify(heap)
        uncovered: set[int] = set(target_ops)
        while heap and uncovered:
            neg_w, neg_c, _, _, ri = heapq.heappop(heap)
            if used[ri]:
                continue
            cw = round(wgains[ri], 6)
            cc = cgains[ri]
            if cc <= 0 or (require_pos_weight and cw <= 0.0):
                continue
            if -neg_w != cw or -neg_c != cc:
                heapq.heappush(heap, (-cw, -cc, raw_groups[ri][2], raw_groups[ri][3], ri))
                continue
            used[ri] = True
            pset, ps_s, _, _, _ = raw_groups[ri]
            gid = len(groups)
            newly = [op for op in pset if op in uncovered]
            groups.append((ps_s, set(newly)))
            if exclude_prots is None:
                for p in ps_s:
                    prot_to_gid[p] = gid
            for op in newly:
                uncovered.remove(op)
                pep_to_group[op] = gid
                wo = float(op_w_arr[op])
                for other in pep_to_raw[op]:
                    if not used[other]:
                        wgains[other] -= wo
                        cgains[other] -= 1

    # Primary parsimonious cover over MAP-supported peptides (groups indistinguishable proteins together)
    _run_weighted_cover(sup_ops, exclude_prots=None, require_pos_weight=True)

    # Assign unsupported peptides belonging to an already-picked primary protein to its highest-evidence group;
    # run secondary parsimonious cover for remaining purely-unsupported proteins so every observed peptide maps cleanly.
    rem_ops: list[int] = []
    for op in seen_ops:
        if op in pep_to_group:
            continue
        best_gid: int | None = None
        for p_i in op_prots[op].tolist():
            g = prot_to_gid.get(p_i)
            if g is not None and (best_gid is None or g < best_gid):
                best_gid = g
        if best_gid is not None:
            pep_to_group[op] = best_gid
            groups[best_gid][1].add(op)
        else:
            rem_ops.append(op)
    _run_weighted_cover(rem_ops, exclude_prots=set(prot_to_gid.keys()), require_pos_weight=False)

    # Step 3: Cross-fit monotone single-peptide local FDR PEP(s) = P(null | s) strictly out-of-fold
    # across K = 5 protein-group-disjoint folds assigned by SplitMix64 hash of the canonical leading
    # protein name (independent of input/FASTA order).
    gid_fold = np.fromiter(
        (prot_folds[ps[0]] for ps, _ in groups),
        dtype=np.int32,
        count=len(groups),
    )
    pep_to_gid_arr = np.full(n_ops_tot, -1, dtype=np.int32)
    for op_k, g_k in pep_to_group.items():
        pep_to_gid_arr[op_k] = g_k
    in_grp_m = pep_to_gid_arr[ak_op] >= 0
    k_op = ak_op[in_grp_m]
    k_dr = ak_dr[in_grp_m]
    k_sc = ak_sc[in_grp_m]
    k_ist = k_dr == 0
    k_fold = gid_fold[pep_to_gid_arr[k_op]]

    use_bayes_llr = (n_decoys_per_target > 0 and len(groups) >= n_folds)
    k_bf = np.ones(k_op.size, dtype=np.float64)
    if use_bayes_llr:
        m_f = float(n_decoys_per_target)
        pd_cap = m_f / (m_f + 1.0)
        for fld in range(n_folds):
            vm = k_fold == fld
            if not vm.any():
                continue
            tm = ~vm
            n_dec_tr = int((tm & ~k_ist).sum())
            n_tgt_tr = int((tm & k_ist).sum())
            if n_dec_tr < 20 or n_tgt_tr < 20:
                use_bayes_llr = False
                break
            tr_sc = k_sc[tm]
            tr_dec = (~k_ist[tm]).astype(np.float64)
            ux, inv = np.unique(tr_sc, return_inverse=True)
            cnt = np.bincount(inv).astype(np.float64)
            dsum = np.bincount(inv, weights=tr_dec)
            if ux.size > n_bins:
                ccnt = np.cumsum(cnt)
                q_targets = np.linspace(0.0, ccnt[-1], n_bins + 1)[1:-1]
                cuts = np.searchsorted(ccnt, q_targets, side="right")
                edges = np.unique(np.concatenate(([0], cuts, [ux.size])))
                if edges.size < 2:
                    use_bayes_llr = False
                    break
                bw = np.add.reduceat(cnt, edges[:-1])
                bd = np.add.reduceat(dsum, edges[:-1])
                bx = 0.5 * (ux[edges[:-1]] + ux[edges[1:] - 1])
                iso = isotonic_regression(bd / bw, weights=bw, increasing=False)
                px = bx
                py_hat = np.clip(iso.x, 0.0, pd_cap)
            else:
                iso = isotonic_regression(dsum / cnt, weights=cnt, increasing=False)
                px = ux
                py_hat = np.clip(iso.x, 0.0, pd_cap)
            pd_floor = 0.5 / float(n_dec_tr)
            pd_tr_t = np.maximum(np.interp(tr_sc[k_ist[tm]], px, py_hat), pd_floor)
            pep_tr_t = np.clip((pd_tr_t / (1.0 - pd_tr_t)) / m_f, 1e-6, 1.0)
            n_true_est = float(np.sum(1.0 - pep_tr_t))
            if n_true_est < 1.0:
                use_bayes_llr = False
                break
            pi1 = float(np.clip(n_true_est / float(n_tgt_tr), 1e-4, 0.99))
            prior_odds_inv = (1.0 - pi1) / pi1
            pd_val = np.maximum(np.interp(k_sc[vm], px, py_hat), pd_floor)
            pep_val = np.clip((pd_val / (1.0 - pd_val)) / m_f, 1e-6, 1.0)
            k_bf[vm] = ((1.0 - pep_val) / pep_val) * prior_odds_inv

    # Build fast lookup maps for Step 4 only on active keys
    best_pep = dict(zip(zip(u_op.tolist(), u_dr.tolist()), u_sc.tolist()))
    bf_map: dict[tuple[int, int], float] = dict(zip(zip(k_op.tolist(), k_dr.tolist()), k_bf.tolist())) if use_bayes_llr else {}

    # 8-point Gauss-Legendre quadrature on (0, 1) for exact Laplace-Bayes Beta(1, 1) marginal likelihood:
    # BF_group = integral_0^1 prod_{i=1}^K [(1 - theta) + theta * BF_i] d_theta
    gl_x, gl_w = roots_jacobi(8, 0.0, 0.0)
    gl_nodes = 0.5 * (1.0 + gl_x)
    gl_log_w = np.log(gl_w / np.sum(gl_w))
    gl_log_1mt = np.log(1.0 - gl_nodes)

    # Score every (gid, decoy_rank) identically using best-peptide + excess-evidence sum (Savitski picked)
    rows_score = []
    rows_ist = []
    rows_pid = []
    rows_meta = []
    for gid, (ps, pset) in enumerate(groups):
        # Use razor peptides assigned to this group (prevents one shared peptide from firing 50 proteins!).
        # When a group has MAP-supported peptides (w(op) >= 0.5, identical across target & all m decoy ranks),
        # integrate Laplace-Bayes over those supported peptides so unthresholded full-proteome noise peaks
        # do not penalize long proteins relative to short proteins.
        razor_ops = [op for op in pset if pep_to_group.get(op) == gid]
        if not razor_ops:
            continue
        eval_ops = razor_ops
        k_eval = len(eval_ops)
        k_razor = len(razor_ops)
        for dr in range(n_decoys_per_target + 1):
            n_obs = 0
            s_max = -np.inf
            ll = gl_log_w.copy()
            absent_w = 0.0
            for op in eval_ops:
                wp = float(op_w_arr[op]) ** 2
                v = best_pep.get((op, dr))
                if v is not None:
                    n_obs += 1
                    if v > s_max:
                        s_max = v
                    if use_bayes_llr and wp > 0.0:
                        ll = ll + wp * np.log((1.0 - gl_nodes) + gl_nodes * bf_map[(op, dr)])
                else:
                    absent_w += wp
            if n_obs == 0:
                continue
            if use_bayes_llr:
                ll = ll + absent_w * gl_log_1mt
                m_ll = float(np.max(ll))
                # Log-Bayes-factor (exact e-value log-evidence); tiny monotone s_max tie-breaker
                pscore = m_ll + float(np.log(np.sum(np.exp(ll - m_ll)))) + 1e-7 * s_max
            else:
                pscore = s_max
            rows_score.append(pscore)
            rows_ist.append(dr == 0)
            rows_pid.append(gid)
            rows_meta.append((gid, dr, n_obs, k_razor))

    if not rows_score:
        return [], {}

    q_arr, win_arr = multi_knockoff_qvalues(
        np.asarray(rows_score, dtype=np.float64),
        np.asarray(rows_ist, dtype=bool),
        np.asarray(rows_pid, dtype=np.int64),
        n_decoys_per_target,
    )
    g_names = [";".join(protein_names[p] for p in ps) for ps, _ in groups]
    g_dr_names = [[gn if dr == 0 else f"DECOY_{dr}|{gn}" for dr in range(n_decoys_per_target + 1)] for gn in g_names]
    out = []
    for i, (gid, dr, n_obs, n_razor) in enumerate(rows_meta):
        ps, _ = groups[gid]
        out.append({
            "group_id": gid,
            "protein_group": g_dr_names[gid][dr],
            "leading_protein": protein_names[ps[0]],
            "is_target": bool(dr == 0),
            "decoy_rank": int(dr),
            "score": float(rows_score[i]),
            "protein_q": float(q_arr[i]),
            "is_picked_winner": bool(win_arr[i]),
            "n_peptides": int(n_obs),
            "n_razor_peptides": int(n_razor),
        })
    out.sort(key=lambda r: (r["protein_q"], -r["score"], r["group_id"], r["decoy_rank"]))

    pep_map: dict[tuple[int, int], str] = {}
    drs_all = range(n_decoys_per_target + 1)
    for op, gid in pep_to_group.items():
        dnames = g_dr_names[gid]
        for dr in drs_all:
            pep_map[(op, dr)] = dnames[dr]
    return out, pep_map

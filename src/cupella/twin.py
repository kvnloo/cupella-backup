"""Plain executable float64 twin reference for CUPELLA core equations.

Intentionally slow, loop-oriented, and free of acceleration indexes or C++ bindings so
differential tests can verify fast kernels directly against the mathematical spec.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Sequence

import numpy as np

MASS_PROTON = 1.007276466621
MASS_H2O = 18.01056468403
MASS_C13_DIFF = 1.00335483507
MASS_CARBAM = 57.02146372057
MASS_PHOSPHO = 79.96633089
MASS_H3PO4 = 97.97689557

AA = {
    "G": 57.02146372057, "A": 71.03711378471, "S": 87.03202840427,
    "P": 97.05276384885, "V": 99.06841391299, "T": 101.04767846841,
    "C": 103.00918478471 + MASS_CARBAM, "I": 113.08406397713,
    "L": 113.08406397713, "N": 114.04292744114, "D": 115.02694302383,
    "Q": 128.05857750528, "K": 128.09496301400, "E": 129.04259308797,
    "M": 131.04048491299, "H": 137.05891185750, "F": 147.06841391299,
    "R": 156.10111102360, "Y": 163.06332853255, "W": 186.07931294986,
}


def ref_averagine3(neutral_mass: float) -> tuple[float, float, float]:
    units = max(0.0, neutral_mass) / 111.1254
    lam = units * (4.9384 * 0.010815 + 1.3577 * 0.00368 + 7.7583 * 0.000115 + 0.0417 * 0.0076)
    p0 = math.exp(-lam)
    p1 = p0 * lam
    p2 = p0 * (0.5 * lam * lam + units * (1.4773 * 0.00205 + 0.0417 * 0.0429))
    n = math.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
    return (1.0, 0.0, 0.0) if n <= 0 else (p0 / n, p1 / n, p2 / n)


def _find_best(mz: Sequence[float], inten: Sequence[float], target: float, tol: float) -> int:
    best = -1
    bi = -1.0
    for i, (m, v) in enumerate(zip(mz, inten)):
        if target - tol <= m <= target + tol and v > bi:
            bi = float(v)
            best = i
    return best


def ref_score_psm(
    mz: Sequence[float],
    inten: Sequence[float],
    seq: str,
    charge: int,
    frag_tol_ppm: float = 20.0,
    frag_tol_da: float = 0.0015,
    frag_shift_ppm: float = 0.0,
    frag_shift_da: float = 0.0,
    mods: dict[int, float] | None = None,
) -> dict[str, float]:
    """Exact local-density Poisson log-likelihood and hyperscore (unindexed brute force)."""
    L = len(seq)
    bins = [0] * 40
    for m in mz:
        b = int(m / 100.0)
        if 0 <= b < 40:
            bins[b] += 1
    max_i = max(inten)
    tic = sum(inten)
    mz_lo, mz_hi = min(mz), max(mz)
    pref = []
    acc = 0.0
    for i, c in enumerate(seq):
        acc += AA[c] + (mods.get(i, 0.0) if mods else 0.0)
        pref.append(acc)
    tot = acc
    n_b = n_y = n_theo = 0
    matched_i = pll = 0.0

    def check(tmz: float, is_b: bool, count_run: bool) -> None:
        nonlocal n_b, n_y, n_theo, matched_i, pll
        if tmz < mz_lo - 1.0 or tmz > mz_hi + 1.0:
            return
        sh = tmz * (1.0 + frag_shift_ppm * 1e-6) + frag_shift_da
        tol = max(frag_tol_da, sh * frag_tol_ppm * 1e-6)
        b = max(0, min(39, int(sh / 100.0)))
        lam = 2.0 * tol * (bins[b] + 0.5) / 100.0
        p_hit = max(1e-9, min(0.999999, -math.expm1(-min(lam, 50.0))))
        n_theo += 1
        pk = _find_best(mz, inten, sh, tol)
        if pk >= 0:
            vi = float(inten[pk])
            pll += -math.log(p_hit) * (0.5 + 0.5 * math.sqrt(vi / max_i))
            matched_i += vi
            if count_run:
                if is_b:
                    n_b += 1
                else:
                    n_y += 1
        else:
            pll += 0.25 * math.log(1.0 - p_hit)

    max_fz = 2 if charge >= 3 else 1
    for fz in range(1, max_fz + 1):
        for k in range(1, L - 1):
            check((pref[k] + fz * MASS_PROTON) / fz, True, fz == 1)
        for k in range(1, L - 1):
            cut = L - 1 - k
            ym = (tot - pref[cut - 1]) + MASS_H2O
            check((ym + fz * MASS_PROTON) / fz, False, fz == 1)
    check(AA[seq[-1]] + (mods.get(L - 1, 0.0) if mods else 0.0) + MASS_H2O + MASS_PROTON, False, False)
    hs = 0.0
    if n_b + n_y > 0:
        hs = math.lgamma(n_b + 1.0) + math.lgamma(n_y + 1.0) + math.log(max(1e-12, (matched_i / max_i) * 100.0))
    return {"hyperscore": hs, "poisson_ll": pll, "n_b": float(n_b), "n_y": float(n_y), "matched_int_frac": min(1.0, matched_i / tic)}


def ref_multi_knockoff_q(scores: Sequence[float], is_target: Sequence[bool], pair_ids: Sequence[int], m: int) -> list[float]:
    """Reference Barber-Candes / Gimenez-Zou paired Multi-Knockoff+ q-values."""
    groups: dict[int, list[int]] = {}
    for i, pid in enumerate(pair_ids):
        groups.setdefault(int(pid), []).append(i)
    winners = []
    for pid, idxs in groups.items():
        ts = [i for i in idxs if is_target[i]]
        ds = [i for i in idxs if not is_target[i]]
        bt = max(ts, key=lambda i: scores[i]) if ts else None
        bd = max(ds, key=lambda i: scores[i]) if ds else None
        if bt is not None and bd is not None:
            if scores[bt] > scores[bd]:
                winners.append((bt, float(scores[bt]), True, pid))
            elif scores[bd] > scores[bt]:
                winners.append((bd, float(scores[bd]), False, pid))
        elif bt is not None:
            winners.append((bt, float(scores[bt]), True, pid))
        elif bd is not None:
            winners.append((bd, float(scores[bd]), False, pid))
    winners.sort(key=lambda x: (-x[1], 1 if x[2] else 0, x[3]))
    t_cum = d_cum = 0
    fdrs = []
    for _, _, ist, _ in winners:
        if ist:
            t_cum += 1
        else:
            d_cum += 1
        fdrs.append((1.0 + d_cum) / (m * t_cum) if t_cum >= 1 else 1.0)
    run_min = 1.0
    qs = [1.0] * len(scores)
    for (idx, _, _, _), fv in zip(reversed(winners), reversed(fdrs)):
        run_min = min(run_min, fv)
        qs[idx] = run_min
    return qs


def ref_nnls(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Reference NNLS via scipy.optimize.nnls."""
    from scipy.optimize import nnls
    x, _ = nnls(np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return x


def ref_entrapment_fdp(n_target: int, n_entrap: int, r_ratio: float) -> tuple[float, float]:
    """Wen et al. (Nature Methods 2025) combined and lower-bound entrapment FDP."""
    denom = max(1, n_target + n_entrap)
    comb = (n_entrap * (1.0 + 1.0 / r_ratio)) / denom
    low = n_entrap / denom
    return comb, low


def ref_bennett_chernoff(xcorr: float, var: float, peak_max: float = 1.0) -> float:
    """Exact Bennett-Chernoff tail log-surprise in nats: (var/M^2)*((1+u)*log(1+u)-u), u=x*M/var."""
    if xcorr <= 0.0 or var <= 1e-18 or peak_max <= 1e-18:
        return 0.0
    m2 = peak_max * peak_max
    u = xcorr * peak_max / var
    return (var / m2) * ((1.0 + u) * math.log1p(u) - u)


def ref_laplace_bayes_pg(
    bfs: Sequence[float],
    k_razor: int,
    weights: Sequence[float] | None = None,
    absent_weight: float | None = None,
) -> float:
    """Exact Beta(1, 1) Laplace-Bayes marginal log-Bayes-factor via 8-pt Gauss-Legendre quadrature."""
    from scipy.special import roots_jacobi
    gl_x, gl_w = roots_jacobi(8, 0.0, 0.0)
    nodes = [0.5 * (1.0 + float(x)) for x in gl_x]
    ws = [float(w) for w in gl_w]
    sw = sum(ws)
    log_w = [math.log(w / sw) for w in ws]
    w_obs = [1.0] * len(bfs) if weights is None else [float(v) for v in weights]
    abs_w = float(max(0, int(k_razor) - len(bfs))) if absent_weight is None else float(absent_weight)
    lls = []
    for lw, th in zip(log_w, nodes):
        acc = lw + abs_w * math.log(1.0 - th)
        for bf, wp in zip(bfs, w_obs):
            if wp > 0.0:
                acc += wp * math.log((1.0 - th) + th * float(bf))
        lls.append(acc)
    mx = max(lls)
    return mx + math.log(sum(math.exp(v - mx) for v in lls))


def ref_protein_prior(
    proteins_of: Sequence[Sequence[int]], factor: Sequence[float], searched: Sequence[int], n_searched: int,
) -> tuple[list[float], list[float], list[float]]:
    """Prior log odds of every peptide from the other peptides of its proteins, the rates of the grid and their law.

    A peptide is there if any of its proteins yields it, a protein with rate r yielding each of its peptides with chance r.
    Peptide i says about protein g only what its other proteins leave unexplained: at rate r its evidence is
    n + (1 - n) * factor[i] with n = (1 - r) * (1 - chance that another protein yields i)."""
    limit = 40.0
    reach = math.log(max(2, n_searched))
    size = math.ceil(4.0 * reach) + 1
    etas = [-reach + 2.0 * reach * k / (size - 1) for k in range(size)]
    rate = [1.0 / (1.0 + math.exp(-e)) for e in etas]
    absent_prob = [1.0 / (1.0 + math.exp(e)) for e in etas]
    absent_log = [(-e - math.log1p(math.exp(-e))) if e > 0.0 else -math.log1p(math.exp(e)) for e in etas]
    law = [1.0 / size] * size

    # Deduplicate per-peptide protein lists first, then merge proteins only when all searched peptides are listed.
    clean = [sorted(set(proteins)) for proteins in proteins_of]
    listed: dict[int, list[int]] = {}
    for i, proteins in enumerate(clean):
        for g in proteins:
            listed.setdefault(g, []).append(i)
    first: dict[tuple[Any, ...], int] = {}
    same: dict[int, int] = {}
    for g in sorted(listed):
        if len(listed[g]) == searched[g]:
            same[g] = first.setdefault((searched[g], *listed[g]), g)
        else:
            same[g] = g
    clean = [sorted({same[g] for g in proteins}) for proteins in clean]
    members: dict[int, list[int]] = {g: [] for g in range(len(searched)) if same.get(g, g) == g}
    for i, proteins in enumerate(clean):
        for g in proteins:
            if factor[i] > 0.0:
                members[g].append(i)
    known = [g for g in members if members[g] or searched[g] > 0]
    other = {(i, g): 0.0 for g in members for i in members[g]}

    def term(i: int, g: int, k: int) -> float:
        n = absent_prob[k] * (1.0 - other[i, g])
        return n + (1.0 - n) * factor[i]

    def likelihood(g: int, leave: int | None = None) -> list[float]:
        """Of all that is known about protein g at every rate, without peptide `leave` (-1: without one of the unseen)."""
        unseen = max(0, searched[g] - len(members[g])) - (1 if leave == -1 and searched[g] > len(members[g]) else 0)
        logs = [unseen * absent_log[k] + sum(math.log(max(1e-300, term(i, g, k))) for i in members[g] if i != leave) for k in range(size)]
        top = max(logs)
        return [math.exp(v - top) for v in logs]

    def expected(g: int, leave: int) -> float:
        w = [a * b for a, b in zip(law, likelihood(g, leave))]
        yes = sum(a * r for a, r in zip(w, rate))
        no = sum(a * q for a, q in zip(w, absent_prob))
        return yes / max(1e-300, yes + no)

    for sweep in range(1, 101):
        like = [likelihood(g) for g in known]
        law = [1.0 / size] * size
        if not like:
            break
        for _ in range(1000):
            sums = [0.0] * size
            for row in like:
                total = max(1e-300, sum(a * b for a, b in zip(row, law)))
                for k in range(size):
                    sums[k] += row[k] / total
            new = [a * s / len(like) for a, s in zip(law, sums)]
            moved = sum(abs(a - b) for a, b in zip(new, law))
            law = new
            if moved < 1e-3:
                break
        rates = {(i, g): expected(g, i) for i, g in other if len(clean[i]) > 1}
        chance = {}
        for i, g in rates:
            ln = sum(math.log1p(-min(1.0 - 1e-15, max(0.0, rates[i, h]))) for h in clean[i] if h != g)
            chance[i, g] = -math.expm1(ln)
        update = {k: v if sweep == 1 else 0.5 * (other[k] + v) for k, v in chance.items()}
        if sum(abs(v - other[k]) for k, v in update.items()) <= 1e-3 * len(update):
            break
        other.update(update)
    out = []
    anywhere = sum(a * r for a, r in zip(law, rate)) / max(1e-300, sum(a * (r + q) for a, r, q in zip(law, rate, absent_prob)))
    for i, proteins in enumerate(clean):
        if len(proteins) == 0:
            ln = math.log1p(-min(1.0 - 1e-15, max(0.0, anywhere)))
        else:
            ln = sum(
                math.log1p(-min(1.0 - 1e-15, max(0.0, rates[i, g] if (i, g) in rates else expected(g, i if factor[i] > 0.0 else -1))))
                for g in proteins
            )
        there = -math.expm1(ln)
        lo = math.log(max(1e-300, there)) - ln
        out.append(max(-limit, min(limit, lo)))
    return out, rate, law


def ref_evidence(x: np.ndarray, right: np.ndarray, n_steps: int = 64) -> tuple[np.ndarray, float]:
    """Log odds of every row that it is a right match by the evidence of its columns, and the penalty on the weights of the columns.

    A column is cut into steps of equal weight, right and chance rows weighing one half each. A row of step k is right with log odds
    start + r[k], r being a random walk whose variance is learned by expectation maximization with a normal law around the likeliest
    walk; missing values have a ratio of their own. A logistic regression weighs the standardized tables; its penalty is the number
    of weights that the rows determine over the sum of their squares."""
    right = np.asarray(right, dtype=bool)
    n1, n0 = int(right.sum()), int((~right).sum())
    start, one = math.log(n1 / n0), (n0 / (n0 + n1), n1 / (n0 + n1))
    tables = []
    for v in np.asarray(x, dtype=np.float32).T:
        seen = np.isfinite(v)
        weight = np.where(right, 0.5 / max(1, int((seen & right).sum())), 0.5 / max(1, int((seen & ~right).sum())))
        edges, since = [], 0.0
        for value in np.unique(v[seen])[:-1]:
            since += float(weight[seen & (v == value)].sum())
            if since >= 1.0 / n_steps * (1.0 - 1e-9) and len(edges) < n_steps - 1:
                edges.append(value)
                since = 0.0
        step = np.array([sum(value > e for e in edges) if ok else -1 for value, ok in zip(v, seen)])
        size = len(edges) + 1
        ones, rows = (np.array([float((keep & (step == k)).sum()) for k in range(size)]) for keep in (right, right | ~right))
        r, rough, links = np.zeros(size), 1.0, np.diff(np.eye(size), axis=0)
        for _ in range(100):
            for _ in range(50):
                p = 1.0 / (1.0 + np.exp(-(start + r)))
                H = np.diag(rows * p * (1.0 - p) + 1e-9) + links.T @ links / rough
                move = np.linalg.solve(H, ones - rows * p - links.T @ (links @ r) / rough)
                r = r + move * min(1.0, 2.0 / max(1e-300, float(np.abs(move).max())))
                if float(np.abs(move).max()) < 1e-6:
                    break
            inverse = np.linalg.inv(H)
            if size < 2:
                break
            better = float(np.clip((((links @ r) ** 2).sum() + np.trace(links @ inverse @ links.T)) / (size - 1), 1e-9, 100.0))
            moved, rough = abs(math.log(better / rough)), better
            if moved < 1e-3:
                break
        c1, c0 = float((right & ~seen).sum()), float((~right & ~seen).sum())
        z = np.where(step < 0, math.log((c1 + one[1]) / (c0 + one[0])) - start, r[np.maximum(step, 0)])
        if z.std() > 1e-6:
            tables.append((z - z.mean()) / z.std())
    if not tables:
        return np.full(right.size, start), 0.0
    Z = np.column_stack([*tables, np.ones(right.size)])
    size = Z.shape[1] - 1
    w, penalty = np.append(np.zeros(size), start), float(size)
    for _ in range(200):
        ridge = np.append(np.full(size, penalty), 0.0)
        for _ in range(100):
            p = 1.0 / (1.0 + np.exp(-(Z @ w)))
            H = (Z * (p * (1.0 - p))[:, None]).T @ Z + np.diag(ridge)
            move = np.linalg.solve(H, Z.T @ (right - p) - ridge * w)
            w = w + move * min(1.0, 5.0 / max(1e-12, float(np.abs(Z @ move).max())))
            if float(np.abs(Z @ move).max()) < 1e-9:
                break
        denom = float(w[:size] @ w[:size])
        better = 1e8 if denom <= 0.0 else min(1e8, max(1e-6, max(1e-3, size - penalty * float(np.trace(np.linalg.inv(H)[:size, :size]))) / denom))
        moved, penalty = abs(math.log(better / penalty)), better
        if moved < 1e-9:
            break
    return Z @ w, penalty


def ref_runs_prior(protein: Sequence[Sequence[float]], log_ratio: Sequence[Sequence[float]], searched: Sequence[Sequence[int]]) -> tuple[list[list[float]], list[float], list[float]]:
    """Prior log odds of every precursor in every run, the grid of effects and their law (similarity-weighted donor runs)."""
    n, runs = len(protein), len(protein[0])
    reach = math.log(max(2, n))
    size = math.ceil(4.0 * reach) + 1
    effect = [-reach + 2.0 * reach * k / (size - 1) for k in range(size)]
    law = [1.0 / size] * size

    def chance(i: int, r: int, b: float) -> float:
        return 1.0 / (1.0 + math.exp(-(protein[i][r] + b)))

    def pres_prob(i: int, r: int) -> float:
        if not searched[i][r] or not math.isfinite(protein[i][r]):
            return 0.0
        lr = log_ratio[i][r]
        if not math.isfinite(lr):
            return 1.0 if lr > 0.0 else 0.0
        z = max(-40.0, min(40.0, protein[i][r] + lr))
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))

    def shown_one(i: int, r: int, b: float) -> float:
        if not searched[i][r]:
            return 0.0
        p = chance(i, r, b)
        return math.log(max(1e-300, 1.0 - p + p * math.exp(log_ratio[i][r])))

    rows = [[math.exp(sum(shown_one(i, r, b) for r in range(runs))) for b in effect] for i in range(n)]
    for _ in range(1000):
        sums = [0.0] * size
        for row in rows:
            total = sum(a * w for a, w in zip(row, law))
            for k in range(size):
                sums[k] += row[k] / total
        new = [w * s / n for w, s in zip(law, sums)]
        moved = sum(abs(a - b) for a, b in zip(new, law))
        law = new
        if moved < 1e-3:
            break

    pres = [[pres_prob(i, r) for i in range(n)] for r in range(runs)]
    donor_w = [[0.0] * runs for _ in range(runs)]
    for q in range(runs):
        for s in range(runs):
            if s == q:
                continue
            xs = [pres[q][i] for i in range(n) if searched[i][q] and searched[i][s]]
            ys = [pres[s][i] for i in range(n) if searched[i][q] and searched[i][s]]
            cnt = len(xs)
            if cnt < 2:
                continue
            mx, my = sum(xs) / cnt, sum(ys) / cnt
            vxx = sum((x - mx) ** 2 for x in xs)
            vyy = sum((y - my) ** 2 for y in ys)
            vxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            dot = sum(x * y for x, y in zip(xs, ys))
            nx2 = sum(x * x for x in xs)
            ny2 = sum(y * y for y in ys)
            sim = 0.0
            if vxx > 1e-12 * cnt and vyy > 1e-12 * cnt:
                sim = max(0.0, vxy / math.sqrt(vxx * vyy))
            elif nx2 > 1e-12 and ny2 > 1e-12:
                sim = max(0.0, dot / math.sqrt(nx2 * ny2))
            donor_w[q][s] = sim

    out = []
    for i in range(n):
        line = []
        for r in range(runs):
            acc = [sum(donor_w[r][s] * shown_one(i, s, b) for s in range(runs) if s != r and donor_w[r][s] > 0.0) for b in effect]
            top = max(acc)
            w = [a * math.exp(v - top) for a, v in zip(law, acc)]
            there = sum(a * chance(i, r, b) for a, b in zip(w, effect)) / sum(w)
            line.append(math.log(max(1e-300, there)) - math.log(max(1e-300, 1.0 - there)))
        out.append(line)
    return out, effect, law

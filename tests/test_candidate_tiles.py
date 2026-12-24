"""Both stages of the fragment search against a plain reference that looks up every ion of every candidate."""
from __future__ import annotations

import numpy as np
import pytest

from cupella import _cupella_ext as ext

PROTON, WATER, AMMONIA, C13, H3PO4 = 1.007276466621, 18.01056468403, 17.02654910153, 1.00335483507, 97.97689557
CARBAM, PHOSPHO = 57.02146372057, 79.96633089
MASS = {
    "G": 57.02146372057, "A": 71.03711378471, "S": 87.03202840427, "P": 97.05276384885, "V": 99.06841391299,
    "T": 101.04767846841, "L": 113.08406397713, "I": 113.08406397713, "N": 114.04292744114, "D": 115.02694302383,
    "Q": 128.05857750528, "K": 128.09496301400, "E": 129.04259308797, "M": 131.04048491299, "H": 137.05891185750,
    "F": 147.06841391299, "R": 156.10111102360, "C": 103.00918478471, "Y": 163.06332853255, "W": 186.07931294986,
}


class Settings:
    """One set of search settings in both forms."""

    def __init__(self, **k: object) -> None:
        d = dict(pre_tol_ppm=20.0, pre_shift_ppm=1.5, frag_tol_ppm=20.0, frag_tol_da=0.0, frag_shift_ppm=-2.0, frag_shift_da=0.0, min_iso_err=-1, max_iso_err=2,
                 min_charge=2, max_charge=4, include_phospho_nl=False, pre_sigma_ppm=3.0, frag_sigma_ppm=4.0, frag_sigma_da=0.0, iso_log_prior=(-2.5, -0.2, -1.8, -3.0))
        d.update(k)
        self.__dict__.update(d)
        self.ext = ext.SearchSettings(**d)

    def half(self, at: float) -> float:
        return max(self.frag_tol_da, at * self.frag_tol_ppm * 1e-6)


def _proteins(rng: np.random.Generator, n: int, length: int = 260) -> tuple[list[str], list[str]]:
    letters = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    p = np.array([8, 1, 5, 7, 4, 7, 2, 6, 6, 10, 2, 4, 5, 4, 5, 7, 5, 7, 1, 3], dtype=float)
    return [f"sp|P{i:04d}|P{i:04d}" for i in range(n)], ["".join(rng.choice(letters, size=length, p=p / p.sum())) for _ in range(n)]


def _spectra(rng: np.random.Generator, db: object, n: int, low_resolution: bool = False) -> tuple[object, list[tuple[int, int, float]]]:
    """Fragment spectra of random peptidoforms of the database among noise, each with one to three queries."""
    seq_idx, _, _, _, mass, _ = db.peptidoform_summary()
    pos, kind = db.peptidoform_modifications()
    sequences, mods, masses = db.all_sequences(), db.variable_mod_masses(), db.residue_masses()
    residue = lambda c: MASS[c] + (CARBAM if c == "C" else 0.0)
    offsets, mz, intensity, pmz, charge, queries = [0], [], [], [], [], []
    for s in range(n):
        i = int(rng.integers(mass.size))
        z = int(rng.integers(2, 5))
        seq = sequences[seq_idx[i]]
        delta = np.zeros(len(seq))
        for p, k in zip(pos[i], kind[i]):
            if p >= 0:
                delta[p] += mods[k]
        prefix = np.cumsum(np.array([residue(c) for c in seq]) + delta)
        b, y = prefix[:-1] + PROTON, prefix[-1] - prefix[:-1] + WATER + PROTON
        ions = np.concatenate([b, y] + ([(b + PROTON) / 2, (y + PROTON) / 2] if z >= 3 else []))
        ions = ions[rng.random(ions.size) < 0.6]
        wide = 0.12 if low_resolution else 2e-6 * ions
        noise = rng.uniform(120, 1900, int(rng.integers(5, 300)))
        m = np.concatenate([ions + rng.normal(0, 1, ions.size) * wide, noise])
        v = np.concatenate([rng.lognormal(5, 1, ions.size), rng.lognormal(3, 1, noise.size)])
        o = np.argsort(m)
        mz.append(m[o]); intensity.append(v[o]); offsets.append(offsets[-1] + m.size)
        at = mass[i] / z + PROTON + rng.normal(0, 2e-6) * mass[i] / z
        pmz.append(at); charge.append(z)
        for q in range(int(rng.integers(1, 4))):
            j = i if q == 0 else int(rng.integers(mass.size))
            zz = z if q == 0 else int(rng.integers(2, 5))
            queries.append((s, zz if rng.random() < 0.8 else 0, float(at if q == 0 else (mass[j] + float(rng.integers(0, 2)) * C13) / zz + PROTON)))
    run = ext.from_arrays(np.array(offsets, dtype=np.int64), np.concatenate(mz), np.concatenate(intensity).astype(np.float32), np.arange(n, dtype=np.int32), np.full(n, 2, dtype=np.uint8),
                          np.arange(n, dtype=np.float32), np.array(pmz), np.zeros(n), np.zeros(n), np.array(charge, dtype=np.int32))
    return run, queries


def _clean(run: object, spectrum: int, queries: list[tuple[int, int, float]], s: Settings) -> dict:
    """Peaks without precursor traces, their scaled intensities, and the peaks that stand out from the noise."""
    d = run.to_dict()
    a, b = int(d["offsets"][spectrum]), int(d["offsets"][spectrum + 1])
    mz, v = d["mz"][a:b], d["intensity"][a:b].astype(np.float64)
    hidden = v <= 0
    for q in queries:
        if q[0] != spectrum:
            continue
        w, z = s.half(q[2]), q[1]
        traces = [(q[2], max(0.01, 1.2 * w))]
        if 1 <= z <= 8:
            traces += [(q[2] + C13 / z, max(0.01, 1.2 * w)), (q[2] + 2 * C13 / z, max(0.01, 1.2 * w)), (q[2] - WATER / z, max(0.01, w)), (q[2] - AMMONIA / z, max(0.01, w))]
            if s.include_phospho_nl:
                traces.append((q[2] - H3PO4 / z, max(0.01, w)))
        for at, half in traces:
            hidden |= np.abs(mz - at) <= half
    mz, v = mz[~hidden], v[~hidden]
    window = np.minimum(mz // 100, 39).astype(int)
    relative, kept = np.zeros(mz.size), np.zeros(mz.size, dtype=bool)
    density, weight = np.full(40, 0.25 / 100), np.full(40, 0.5)
    root = np.sqrt(v)
    for w in np.unique(window):
        k = np.flatnonzero(window == w)
        relative[k] = root[k] / max(root[k].max(), 0.15 * root.max())
        most = max(4, int(0.10 * 100 / max(1e-6, 2 * s.half((w + 0.5) * 100))))
        best = k[np.lexsort((k, -v[k]))][:most]
        kept[best] = True
        density[w] = (best.size + 0.25) / 100
        weight[w] = np.mean(0.5 + 0.5 * root[best] / root.max())
    return {"mz": mz, "v": v, "relative": relative, "kept": kept, "density": density, "weight": weight, "root": root}


def _rough(c: dict, s: Settings, seq: str, delta: np.ndarray, mass: float, target: float, z: int, isotope: int) -> tuple[float, int]:
    """Rough score of one candidate, and its number of matched b and y ions."""
    from math import exp, expm1, lgamma, log, log1p, sqrt

    n = len(seq)
    prefix = np.cumsum(np.array([MASS[a] + (CARBAM if a == "C" else 0.0) for a in seq]) + delta)
    total = prefix[-1]
    phospho = np.cumsum([(abs(d - PHOSPHO) < 1e-3) and a in "ST" for a, d in zip(seq, delta)])
    ions = [(prefix[k] + PROTON, "b", 1.0) for k in range(1, n - 1)] + [(total - prefix[k] + WATER + PROTON, "y", 1.0) for k in range(0, n - 2)]
    if s.include_phospho_nl:
        ions += [(prefix[k] - H3PO4 + PROTON, "", 1.0) for k in range(1, n - 1) if phospho[k] > 0]
        ions += [(total - prefix[k] + WATER - H3PO4 + PROTON, "", 1.0) for k in range(0, n - 2) if phospho[-1] > phospho[k]]
    if z >= 3:
        ions += [((prefix[k] + 2 * PROTON) / 2, "b", 0.75) for k in range(1, n - 1)] + [((total - prefix[k] + WATER + 2 * PROTON) / 2, "y", 0.75) for k in range(0, n - 2)]
    ions.append((MASS[seq[-1]] + (CARBAM if seq[-1] == "C" else 0.0) + delta[-1] + WATER + PROTON, "", 1.0))
    chance = lambda w, half: min(max(-expm1(-min(2 * half * c["density"][w], 50.0)), 1e-9), 0.999999)
    evidence = signal = current = 0.0
    hits = {"b": 0, "y": 0}
    for mz, kind, share in ions:
        at = mz * (1 + s.frag_shift_ppm * 1e-6) + s.frag_shift_da
        near = np.flatnonzero(np.abs(c["mz"] - at) <= np.maximum(s.frag_tol_da, c["mz"] * s.frag_tol_ppm * 1e-6))
        if near.size == 0:
            continue
        p = int(near[np.lexsort((near, -c["v"][near]))][0])
        signal += share * c["relative"][p]
        if not c["kept"][p]:
            continue
        half = s.half(c["mz"][p])
        evidence += -0.30 * log(chance(min(int(c["mz"][p] // 100), 39), half)) * (0.5 + 0.5 * c["root"][p] / c["root"].max())
        if s.frag_sigma_ppm > 0 or s.frag_sigma_da > 0:
            sigma = max(0.1, s.frag_sigma_ppm / s.frag_tol_ppm if s.frag_tol_ppm > 0 else s.frag_sigma_da / s.frag_tol_da)
            e = abs(at - c["mz"][p]) / half / sigma
            evidence += 0.35 * min(2.5, max(-2.5, log(0.7978845608028654 / sigma) - 2.5 * log1p(0.25 * e * e)))
        current += c["v"][p] / c["v"].max()
        if kind:
            hits[kind] += 1
    windows = range(min(int(c["mz"][0] // 100), 39), min(int(c["mz"][-1] // 100), 39) + 1)
    miss = background = variance = 0.0
    for w in windows:
        half = s.half((w + 0.5) * 100)
        inside = c["relative"][np.minimum(c["mz"] // 100, 39) == w]
        part, p = min(1.0, 2 * half / 100), chance(w, half)
        miss += -log(p) * p * c["weight"][w]
        background += part * inside.sum()
        variance += max(1e-6, part * (inside**2).sum() - (part * inside.sum()) ** 2)
    miss, background, variance = 0.30 * miss / len(windows), background / len(windows), variance / len(windows)
    one, two = 2 * n - 3, (2 * n - 4 if z >= 3 else 0)
    x, v = signal - background * (one + 0.75 * two), variance * (one + 0.5625 * two)
    surprise = (v + x) * log((v + x) / v) - x if x > 0 else x / sqrt(max(1.0, v))
    ppm = 1e6 * (target - mass) / (target + z * PROTON) / max(0.8, s.pre_sigma_ppm) if s.pre_sigma_ppm > 0 else 0.0
    score = s.iso_log_prior[isotope + 1] - 2.5 * log1p(0.25 * ppm * ppm) - miss * (one + two) + evidence + 0.35 * surprise
    if hits["b"] + hits["y"] > 0:
        score += 0.5 * (lgamma(hits["b"] + 1) + lgamma(hits["y"] + 1) + log(100 * current))
    return score, hits["b"] + hits["y"]


def _full(c: dict, s: Settings, seq: str, delta: np.ndarray, mass: float, pmz: float, z: int, isotope: int) -> dict:
    """Full score of one candidate with everything it is made of."""
    from math import expm1, lgamma, log, log1p, sqrt

    n = len(seq)
    prefix = np.cumsum(np.array([MASS[a] + (CARBAM if a == "C" else 0.0) for a in seq]) + delta)
    total = prefix[-1]
    phospho = np.cumsum([(abs(d - PHOSPHO) < 1e-3) and a in "ST" for a, d in zip(seq, delta)])
    series: list[list[tuple[float, str, int]]] = []
    for f in (1, 2) if z >= 3 else (1,):
        b, y = [], []
        for k in range(1, n - 1):
            b.append(((prefix[k] + f * PROTON) / f, "b", f))
            if s.include_phospho_nl and f == 1 and phospho[k] > 0:
                b.append((prefix[k] - H3PO4 + PROTON, "", 1))
            before = n - 2 - k
            y.append(((total - prefix[before] + WATER + f * PROTON) / f, "y", f))
            if s.include_phospho_nl and f == 1 and phospho[-1] > phospho[before]:
                y.append((total - prefix[before] + WATER - H3PO4 + PROTON, "", 1))
        series += [b, y]
    series.append([(MASS[seq[-1]] + (CARBAM if seq[-1] == "C" else 0.0) + delta[-1] + WATER + PROTON, "", 1)])
    mz, v, rel, kept, root = c["mz"], c["v"], c["relative"], c["kept"], c["root"]
    cell = np.minimum(mz.astype(int), 4095)
    low, high = int(max(0.0, mz[0] - 2)), int(mz[-1] + 2)

    def background(at: float) -> tuple[float, float]:
        k = min(max(int(at), low), high)
        lo, hi = max(0, k - 75), min(4096, k + 76)
        inside = rel[(cell >= lo) & (cell < hi)]
        part = min(2 * s.half(at), 151.0) / (hi - lo)
        return part * inside.sum(), part * (inside**2).sum()

    def strongest(at: float, value: np.ndarray, among: np.ndarray) -> int:
        near = np.flatnonzero((np.abs(mz - at) <= s.half(at)) & among)
        return int(near[np.lexsort((near, -value[near]))][0]) if near.size else -1

    o = dict.fromkeys(("n_b", "n_y", "n_b2", "n_y2", "n_theo", "xcorr", "poisson_ll", "frag_mass_ll"), 0.0)
    everything = np.ones(mz.size, dtype=bool)
    variance = matched = roots = 0.0
    errors, runs, pairs = [], [0], 0
    for ions in series:
        run = 0
        for at0, kind, f in ions:
            if at0 < mz[0] - 1 or at0 > mz[-1] + 1:
                continue
            at = at0 * (1 + s.frag_shift_ppm * 1e-6) + s.frag_shift_da
            half, w = s.half(at), 1.0 if f == 1 else 0.75
            mean, square = background(at)
            p, k = strongest(at, rel, everything), strongest(at, v, kept)
            o["xcorr"] += w * ((rel[p] if p >= 0 else 0.0) - mean)
            variance += w * w * max(1e-6, square - mean * mean)
            b = min(int(at // 100), 39)
            chance = min(max(-expm1(-min(2 * half * c["density"][b], 50.0)), 1e-9), 0.999999)
            o["poisson_ll"] += log(chance) * chance * c["weight"][b]
            o["n_theo"] += 1
            if k < 0:
                run = run if kind == "" or f == 2 else 0
                continue
            o["poisson_ll"] -= log(chance) * (0.5 + 0.5 * root[k] / root.max())
            matched += v[k]
            roots += root[k]
            errors.append((mz[k] - at) / half)
            if s.frag_sigma_ppm > 0 or s.frag_sigma_da > 0:
                sigma = max(s.frag_sigma_da, at * s.frag_sigma_ppm * 1e-6, 0.1 * half)
                e = (mz[k] - at) / sigma
                o["frag_mass_ll"] += min(2.5, max(-2.5, log(0.7978845608028654 * half / sigma) - 2.5 * log1p(0.25 * e * e)))
            if kind == "":
                continue
            o["n_" + kind + ("2" if f == 2 else "")] += 1
            if f == 1:
                run += 1
                pairs += run >= 2
                runs.append(run)
    nb, ny = o["n_b"] + o["n_b2"], o["n_y"] + o["n_y2"]
    o["hyperscore"] = lgamma(nb + 1) + lgamma(ny + 1) + log(100 * matched / v.max()) if nb + ny > 0 else 0.0
    x, u = o["xcorr"], max(1e-6, variance)
    o["xcorr_z"] = (u + x) * log1p(x / u) - x if x > 0 else x / sqrt(max(1.0, variance))
    current = v[kept].sum()
    o["matched_int_frac"] = min(1.0, matched / current)
    o["sqrt_cosine"] = min(1.0, roots / sqrt(current) / sqrt(max(1.0, o["n_theo"])))
    o["series_cont"], o["max_run"] = pairs / (2 * (n - 2)), max(runs)
    o["frag_rms_err"] = sqrt(np.mean(np.square(errors))) if errors else 1.0
    calc = (mass + isotope * C13) / z + PROTON
    true_mz = pmz / (1 + s.pre_shift_ppm * 1e-6)
    o["pre_ppm"] = 1e6 * (true_mz - calc) / calc
    ppm = o["pre_ppm"] / max(0.8, s.pre_sigma_ppm) if s.pre_sigma_ppm > 0 else 0.0
    # a2 and the losses of water and ammonia
    water, ammonia = np.cumsum([a in "STED" for a in seq]), np.cumsum([a in "RKQN" for a in seq])
    losses = [prefix[1] - 27.99491461957 + PROTON]
    for k in range(1, n - 1):
        before = n - 2 - k
        y = total - prefix[before] + WATER + PROTON
        losses += [prefix[k] + PROTON - WATER] * int(water[k] > 0) + [prefix[k] + PROTON - AMMONIA] * int(ammonia[k] > 0)
        losses += [y - WATER] * int(water[-1] > water[before]) + [y - AMMONIA] * int(ammonia[-1] > ammonia[before])
    nl = 0.0
    for at0 in losses:
        if mz[0] - 1 <= at0 <= mz[-1] + 1:
            at = at0 * (1 + s.frag_shift_ppm * 1e-6) + s.frag_shift_da
            p = strongest(at, rel, everything)
            nl += (rel[p] if p >= 0 else 0.0) - background(at)[0]
    o["nl_xcorr"] = nl / sqrt(n)
    o["comb_score"] = 0.5 * o["hyperscore"] + 0.3 * o["poisson_ll"] + 0.35 * o["xcorr_z"] + 0.35 * o["frag_mass_ll"] - 2.5 * log1p(0.25 * ppm * ppm) + s.iso_log_prior[isotope + 1] + 0.6 * o["nl_xcorr"]
    return o


class Case:
    """One database, its spectra and queries, and all candidates of every query."""

    def __init__(self, name: str) -> None:
        changed, digest, acquisition = CASES[name]
        rng = np.random.default_rng(len(name))
        names, proteins = _proteins(rng, 30)
        d = dict(var_ox_m=True, var_phospho_sty=False, var_pala=False, custom_var_mods=[])
        d.update(digest)
        self.db = ext.build_digest_db(names, proteins, 6, 30, 1, 3, d["var_ox_m"], d["var_phospho_sty"], d["var_pala"], 2, True, True, 2, d["custom_var_mods"], [], 0, 0, 1)
        self.settings = Settings(**changed)
        self.run, self.queries = _spectra(rng, self.db, 24, **acquisition)
        self.unmixed = ext.Unmixed(self.run, *[list(x) for x in zip(*self.queries)])
        self.seq_idx, _, self.decoy_rank, _, self.mass, _ = self.db.peptidoform_summary()
        self.pos, self.kind = self.db.peptidoform_modifications()
        self.sequences, self.mods = self.db.all_sequences(), self.db.variable_mod_masses()

    def peptide(self, i: int) -> tuple[str, np.ndarray]:
        seq = self.sequences[self.seq_idx[i]]
        delta = np.zeros(len(seq))
        for p, k in zip(self.pos[i], self.kind[i]):
            if p >= 0:
                delta[p] += self.mods[k]
        return seq, delta

    def candidates(self, q: int) -> list[tuple[int, int, int, float]]:
        """Peptidoform, charge, isotope offset and target mass of everything inside the precursor tolerance."""
        s, (_, charge, pmz) = self.settings, self.queries[q]
        out = []
        for z in ([charge] if charge else [2, 3, 4]):
            for isotope in range(-1, 3):
                target = (pmz / (1 + s.pre_shift_ppm * 1e-6) - PROTON) * z - isotope * C13
                if target >= 400:
                    out += [(int(i), z, isotope, target) for i in np.flatnonzero(np.abs(self.mass - target) <= max(0.002, pmz * s.pre_tol_ppm * 1e-6 * z))]
        return out


CASES = {
    "high resolution": ({}, {}, {}),
    "phospho": ({"include_phospho_nl": True}, {"var_phospho_sty": True}, {}),
    "low resolution": ({"frag_tol_ppm": 0.0, "frag_tol_da": 0.35, "frag_sigma_ppm": 0.0, "frag_sigma_da": 0.12, "frag_shift_ppm": 0.0, "frag_shift_da": 0.03}, {}, {"low_resolution": True}),
    "no mass evidence": ({"frag_sigma_ppm": 0.0, "pre_sigma_ppm": 0.0, "frag_tol_ppm": 45.0}, {}, {}),
    "negative modification": ({}, {"custom_var_mods": [(5, "M", -48.003371)]}, {}),
}


@pytest.fixture(scope="module", params=CASES)
def case(request: pytest.FixtureRequest) -> Case:
    return Case(request.param)


def test_rough_scores_equal_the_plain_reference(case: Case) -> None:
    s, checked = case.settings, 0
    rough = ext.rough_search(case.run, case.db, s.ext, case.unmixed, 3)
    hits = ext.full_search(case.run, case.db, s.ext, case.unmixed, rough, 0, len(rough), 5, 2)
    for q, (spectrum, _, _) in enumerate(case.queries):
        c = _clean(case.run, spectrum, case.queries, s)
        want = {(i, z, iso): _rough(c, s, *case.peptide(i), float(case.mass[i]), target, z, iso) for i, z, iso, target in case.candidates(q)}
        got = {(p, z, iso): score for score, p, z, iso in rough.candidates(q)}
        matched_all = {k: v for k, v in want.items() if v[1] > 0}
        # RoughScores keeps the best peptidoform per distinct peptide sequence up to kBest = 16
        best_by_seq: dict[str, tuple[tuple[int, int, int], tuple[float, int]]] = {}
        for k, v in matched_all.items():
            sq = int(case.seq_idx[k[0]])
            if sq not in best_by_seq or v[0] > best_by_seq[sq][1][0]:
                best_by_seq[sq] = (k, v)
        matched = {k: v for k, v in best_by_seq.values()}
        assert len(got) == min(16, len(matched))
        assert len({int(case.seq_idx[k[0]]) for k in got}) == len(got)
        assert list(got.values()) == sorted(got.values(), reverse=True)
        for key, score in got.items():      # rounding: a common part, and up to 0.004 per ion from the table of mass errors
            assert score == pytest.approx(want[key][0], abs=0.02 + 0.004 * want[key][1]), (q, key)
        if matched:
            lowest = min(got.values())
            got_seqs = {int(case.seq_idx[k[0]]) for k in got}
            assert all(int(case.seq_idx[key[0]]) in got_seqs for key, (score, n_hits) in matched.items() if score > lowest + 0.04 + 0.008 * n_hits)
            checked += len(got)
        row = np.flatnonzero(hits["query_idx"] == q)
        if row.size:
            scores = np.array([v[0] for v in want.values()])
            assert hits["spec_cand_count"][row[0]] == len(want)
            assert hits["spec_score_mean"][row[0]] == pytest.approx(scores.mean(), abs=0.02)
            assert hits["spec_score_std"][row[0]] == pytest.approx(scores.std(ddof=1) if scores.size > 1 else 0.0, abs=0.03)
    assert checked > 100


def test_full_scores_equal_the_plain_reference(case: Case) -> None:
    s = case.settings
    rough = ext.rough_search(case.run, case.db, s.ext, case.unmixed, 2)
    hits = ext.full_search(case.run, case.db, s.ext, case.unmixed, rough, 0, len(rough), 5, 2)
    columns = ("n_b", "n_y", "n_b2", "n_y2", "n_theo", "xcorr", "poisson_ll", "frag_mass_ll", "hyperscore", "xcorr_z", "matched_int_frac", "sqrt_cosine",
               "series_cont", "max_run", "frag_rms_err", "pre_ppm", "nl_xcorr", "comb_score")
    clean = {k: _clean(case.run, k, case.queries, s) for k in {q[0] for q in case.queries}}
    assert len(hits["pf_idx"]) > 100
    for r in range(len(hits["pf_idx"])):
        q, i = int(hits["query_idx"][r]), int(hits["pf_idx"][r])
        spectrum, _, pmz = case.queries[q]
        want = _full(clean[spectrum], s, *case.peptide(i), float(case.mass[i]), pmz, int(hits["charge"][r]), int(hits["isotope_err"][r]))
        for name in columns:
            assert hits[name][r] == pytest.approx(want[name], rel=1e-5, abs=1e-5), (q, name)
    # The best peptide of an exhaustive full search is found, whatever its rough score was.
    n_confident = 0
    for q in range(0, len(case.queries), 2):
        spectrum, _, pmz = case.queries[q]
        scores = [_full(clean[spectrum], s, *case.peptide(i), float(case.mass[i]), pmz, z, iso) for i, z, iso, _ in case.candidates(q)]
        best = max((o["comb_score"] for o in scores if o["n_b"] + o["n_y"] + o["n_b2"] + o["n_y2"] >= 2), default=-np.inf)
        if best > 15:
            n_confident += 1
            row = np.flatnonzero((hits["query_idx"] == q) & (hits["rank"] == 0))
            assert hits["comb_score"][row[0]] == pytest.approx(best, rel=1e-5)
    assert n_confident > 5


def _same(a: dict, b: dict) -> None:
    for name in a:
        np.testing.assert_array_equal(np.asarray(a[name]), np.asarray(b[name]), err_msg=name)


def test_hits_do_not_depend_on_threads_or_blocks(case: Case) -> None:
    s, n = case.settings.ext, len(case.unmixed)
    whole = ext.full_search(case.run, case.db, s, case.unmixed, ext.rough_search(case.run, case.db, s, case.unmixed, 1), 0, n, 5, 1)
    rough = ext.rough_search(case.run, case.db, s, case.unmixed, 5)
    parts = [ext.full_search(case.run, case.db, s, case.unmixed, rough, a, min(a + 5, n), 5, 3) for a in range(0, n, 5)]
    assert any(case.queries[a - 1][0] == case.queries[a][0] for a in range(5, n, 5))      # a block border inside a spectrum
    _same(whole, {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in whole})


def test_queries_below_the_typical_decoy_stop_after_the_first_stage() -> None:
    case = Case("high resolution")
    s = case.settings.ext
    rough = ext.rough_search(case.run, case.db, s, case.unmixed, 2)
    best = [rough.candidates(q)[0] if rough.candidates(q) else None for q in range(len(rough))]
    decoys = sorted(b[0] for b in best if b is not None and case.decoy_rank[b[1]] > 0)
    assert len(decoys) > 10
    rough.drop_below_typical_decoy(case.db)
    typical = decoys[len(decoys) // 2]
    for q, b in enumerate(best):
        assert (len(rough.candidates(q)) > 0) == (b is not None and b[0] >= typical)


def test_bad_query_lists_are_refused() -> None:
    case = Case("high resolution")
    s = case.settings.ext
    with pytest.raises(ValueError):
        ext.Unmixed(case.run, [1, 0], [2, 2], [500.0, 500.0])
    with pytest.raises(IndexError):
        ext.Unmixed(case.run, [10_000], [2], [500.0])
    with pytest.raises(ValueError):
        ext.Unmixed(case.run, [0], [2, 3], [500.0])
    rough = ext.rough_search(case.run, case.db, s, case.unmixed, 2)
    for a, b in ((-1, 3), (3, 2), (0, len(rough) + 1)):
        with pytest.raises(IndexError):
            ext.full_search(case.run, case.db, s, case.unmixed, rough, a, b, 5, 2)
    with pytest.raises(IndexError):
        ext.full_search(case.run, case.db, s, ext.Unmixed(case.run, [0], [2], [500.0]), rough, 0, 1, 5, 2)
    empty = ext.Unmixed(case.run, [], [], [])
    assert len(ext.full_search(case.run, case.db, s, empty, ext.rough_search(case.run, case.db, s, empty, 2), 0, 0, 5, 2)["spec_idx"]) == 0

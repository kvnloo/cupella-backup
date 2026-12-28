"""Ion mobility in DIA: where in the mobility of a run the ions of a library entry are expected, and which isolation cell holds them."""

from __future__ import annotations

from typing import Any

import numpy as np

from .calibration import robust_mad
from .fdr import assign_group_folds
from .library import MASS_PROTON, SpectralLibrary

_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
_FOLDS = 3
_FEW = 50                   # matches needed to learn anything
_REACH = 3.0                # half width of a mobility window, in standard deviations
_FAR = 10.0
_SLICE = 3.0                # width of a mobility slice, in standard deviations of the mobility peak of one ion species


def _least_squares(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Ridge regression (one unit in standardized columns) that wrong matches hardly pull."""
    mean, width = x.mean(axis=0), x.std(axis=0)
    width[width < 1e-9] = np.inf
    z, w, level = (x - mean) / width, np.ones(y.size), float(np.median(y))
    slope = np.zeros(x.shape[1])
    for _ in range(10):
        level = float(np.average(y - z @ slope, weights=w))
        slope = np.linalg.solve((z * w[:, None]).T @ z + np.eye(x.shape[1]), (z * w[:, None]).T @ (y - level))
        off = y - level - z @ slope
        w = 1.0 / (1.0 + (off / (2.0 * max(1e-6, robust_mad(off)))) ** 2)
    return mean, width, level, slope


class MobilityModel:
    """Expected 1/K0 of every pair of a target and its decoys, learned from confident matches of the run: how it departs from the mobility that the
    library states, if it states one, else from the surface law (mobility times charge grows with mass to the 2/3) by charge, mass and composition.
    A pair is never predicted by its own match or those of its relatives (`group`)."""

    def __init__(self, library: SpectralLibrary, sequences: list[str], group: np.ndarray, peak: float) -> None:
        n = len(sequences)
        target = np.flatnonzero(library.decoy_rank == 0)
        pair = library.pair_id[target]
        self.pair_of = library.pair_id
        self.charge, mass, self.known = np.ones(n), np.full(n, 1000.0), np.full(n, np.nan)
        self.charge[pair] = library.charge[target]
        mass[pair] = (library.precursor_mz[target] - MASS_PROTON) * library.charge[target]
        if library.mobility is not None:
            self.known[pair] = library.mobility[target]
        self.kind = np.clip(self.charge.astype(np.int64), 1, 4) - 1
        self.log_mass = np.log(np.maximum(mass, 100.0))
        letters = np.frombuffer("".join(sequences).encode("ascii", errors="replace"), dtype=np.uint8)
        self.length = np.fromiter((len(s) for s in sequences), dtype=np.int64, count=n)
        code = np.full(256, len(_RESIDUES), dtype=np.int64)
        code[np.frombuffer(_RESIDUES.encode(), dtype=np.uint8)] = np.arange(len(_RESIDUES))
        width = len(_RESIDUES) + 1
        self.count = np.bincount(np.repeat(np.arange(n), self.length) * width + code[letters], minlength=n * width).reshape(n, width)[:, :-1].astype(np.uint8)
        self.fold = assign_group_folds(group, _FOLDS)
        self.peak = max(1e-4, peak)                             # standard deviation of the mobility peak of one ion species
        self.scatter = self.peak                                # and of the centroids that it leaves
        self.at, self.sigma = np.full(n, np.nan), np.full(n, np.inf)
        if library.mobility_sigma is not None:
            self.at, self.sigma = self.known.copy(), np.where(np.isfinite(self.known), library.mobility_sigma, np.inf)

    def _start(self, pair: np.ndarray, stated: bool) -> np.ndarray:
        """Logarithm of mobility times charge before anything is learned, for the surface law up to a constant."""
        return np.log(self.known[pair] * self.charge[pair]) if stated else 2.0 / 3.0 * self.log_mass[pair]

    def _columns(self, pair: np.ndarray, stated: bool, bounds: np.ndarray | None = None) -> np.ndarray:
        kind = np.equal.outer(self.kind[pair], np.arange(4)).astype(np.float64)
        if stated:
            x = self._start(pair, True)
            if bounds is None:
                xc = x[:, None]
                return np.hstack([kind, kind * xc, kind * xc ** 2, kind * xc ** 3])
            # Exact C^1 natural-boundary tangent continuation outside per-charge training anchor range [lo, hi]:
            # f(x) = f(edge) + f'(edge) * (x - edge) so cubic x^3 never explodes on extrapolated entries!
            lo = bounds[self.kind[pair], 0]
            hi = bounds[self.kind[pair], 1]
            xe = np.clip(x, lo, hi)
            dx = x - xe
            x1 = (xe + dx)[:, None]
            x2 = (xe ** 2 + 2.0 * xe * dx)[:, None]
            x3 = (xe ** 3 + 3.0 * (xe ** 2) * dx)[:, None]
            return np.hstack([kind, kind * x1, kind * x2, kind * x3])
        x, length = self.log_mass[pair][:, None], np.maximum(1, self.length[pair])[:, None].astype(np.float64)
        share = self.count[pair] / length
        return np.hstack([kind, kind * x, kind * x ** 2, share, share * (self.kind[pair] >= 2)[:, None], length, 1.0 / length])

    def learn(self, entry: np.ndarray, seen: np.ndarray) -> None:
        """`seen`: per match the mobility of its fragments, how far they are from each other, and the mobility of its precursor."""
        pair, mobility = self.pair_of[entry], seen[:, 0].astype(np.float64)
        if pair.size < _FEW:
            return
        self.scatter = float(np.clip(np.median(seen[:, 1]) * np.sqrt(np.pi / 2.0), 0.1 * self.peak, self.peak))
        self.at, self.sigma = np.full(self.at.size, np.nan), np.full(self.at.size, np.inf)
        there = np.isfinite(self.known)
        for stated in (False, True):
            use = there[pair] if stated else np.ones(pair.size, dtype=bool)
            if int(use.sum()) < _FEW:
                continue
            p, y = pair[use], np.log(mobility[use] * self.charge[pair[use]]) - self._start(pair[use], stated)
            fold = self.fold[p]
            off = np.full(p.size, np.nan)
            models: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray | None] | None] = []
            for f in range(_FOLDS):
                tr = fold != f
                if not tr.any():
                    models.append(None)
                    continue
                bnds = None
                if stated:
                    xs_tr = self._start(p[tr], True)
                    g_lo, g_hi = float(np.min(xs_tr)), float(np.max(xs_tr))
                    bnds = np.tile(np.array([[g_lo, g_hi]], dtype=np.float64), (4, 1))
                    for k in range(4):
                        mk = self.kind[p[tr]] == k
                        if int(mk.sum()) >= 2:
                            bnds[k, 0], bnds[k, 1] = float(np.min(xs_tr[mk])), float(np.max(xs_tr[mk]))
                x_tr = self._columns(p[tr], stated, bnds)
                mean, width, level, slope = _least_squares(x_tr, y[tr])
                models.append((mean, width, level, slope, bnds))
                va = ~tr
                if va.any():
                    held = p[va]
                    x_va = self._columns(held, stated, bnds)
                    off[va] = mobility[use][va] - np.exp(self._start(held, stated) + level + (x_va - mean) / width @ slope) / self.charge[held]
            fin = np.isfinite(off)
            if not fin.any():
                continue
            sig_g = max(1e-4, robust_mad(off[fin]))
            sigma = np.full(4, sig_g)
            # Smooth Empirical-Bayes variance shrinkage by per-charge degrees of freedom (nu0 = 5, zero hard n < 50 cliff!).
            for k in range(4):
                own = off[fin & (self.kind[p] == k)]
                nk = int(own.size)
                if nk >= 5:
                    sig_k = max(1e-4, 1.4826 * float(np.median(np.abs(own))))
                    sigma[k] = float(np.sqrt((5.0 * sig_g * sig_g + nk * sig_k * sig_k) / (5.0 + nk)))
            rows = np.flatnonzero(there) if stated else np.arange(self.at.size)
            for part in np.array_split(rows, max(1, rows.size // 100_000)):
                for f, mdl in enumerate(models):
                    if mdl is None:
                        continue
                    mean, width, level, slope, bnds = mdl
                    mine = self.fold[part] == f
                    if mine.any():
                        pm = part[mine]
                        block = self._columns(pm, stated, bnds)
                        self.at[pm] = np.exp(self._start(pm, stated) + level + (block - mean) / width @ slope) / self.charge[pm]
                self.sigma[part] = sigma[self.kind[part]]

    def share_seen(self, spectra: list[np.ndarray]) -> float:
        """Share of the peaks of a spectrum that lie in the mobility window around one of them."""
        if not self.learned:
            return 1.0
        reach, seen, all_pairs = float(np.median(self._reach())), 0.0, 0.0
        for m in spectra:
            m = np.sort(m)
            seen += float((np.searchsorted(m, m + reach, side="right") - np.searchsorted(m, m - reach, side="left")).sum())
            all_pairs += float(m.size) ** 2
        return seen / max(1.0, all_pairs)

    @property
    def learned(self) -> bool:
        return bool(np.isfinite(self.sigma).any())

    @property
    def slice(self) -> float:
        """Width of the slices in which an entry is looked for. They overlap by half, so one of them holds nearly all ions of a species."""
        return _SLICE * self.peak

    def _reach(self) -> np.ndarray:
        """Half width of the window of every pair: a weak fragment leaves a single point, which lies anywhere in the mobility peak of its species."""
        return _REACH * np.hypot(self.sigma, self.peak)

    def window(self, entry: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        """Range of mobilities in which to look for the ions of library entries (all of them by default); None as long as nothing is known."""
        if not self.learned:
            return None
        pair, reach = self.pair_of if entry is None else self.pair_of[entry], self._reach()
        lo, hi = np.where(np.isfinite(self.at), self.at - reach, 0.0), np.where(np.isfinite(self.at), self.at + reach, np.inf)
        return lo.astype(np.float32)[pair], hi.astype(np.float32)[pair]

    def finish(self) -> None:
        """Keep only what is asked for once a run is done."""
        del self.count, self.length, self.log_mass, self.known, self.fold
        self.at, self.sigma = self.at.astype(np.float32), self.sigma.astype(np.float32)

    def evidence(self, entry: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """Three columns, the first being better the higher it is: how close the mobility of a candidate is to the expected one, how far its fragments are
        from each other, and how far its precursor in the survey scans is from them."""
        pair = self.pair_of[entry]
        away = np.abs(seen[:, 0] - self.at[pair]) / np.hypot(self.sigma[pair], self.scatter)
        survey = np.where(seen[:, 2] > 0.0, np.abs(seen[:, 2] - seen[:, 0]) / self.scatter, _REACH)
        return np.column_stack([-np.minimum(np.where(np.isfinite(away), away, 1.0), _FAR), np.minimum(seen[:, 1] / self.scatter, _FAR), np.minimum(survey, _FAR)])

    def info(self) -> dict[str, Any]:
        return {
            "peak": round(self.peak, 5), "scatter": round(self.scatter, 5), "stated": round(float(np.isfinite(self.known).mean()), 3),
            "sigma_by_charge": {k + 1: round(float(np.median(self.sigma[self.kind == k])), 5) for k in range(4) if (self.kind == k).any() and self.learned},
        }


def sliced(ext: Any, run: Any, cut_fragments: bool, n_threads: int) -> Any:
    """The run as slices of mobility, half overlapping, of which survey and fragment spectra belong together."""
    return ext.mobility_slices(run, _SLICE * float(run.mobility_peak), cut_fragments, n_threads)


def at_home(ext: Any, slices: Any, envelopes: Any, tol_ppm: float) -> Any:
    """Every isotope envelope once, in the slice whose middle is closest to its mobility."""
    spec, _, mz = envelopes.queries()
    away = ext.survey_mobility(slices, spec, mz, tol_ppm) - np.asarray(slices.metadata()["faims_cv"])[spec]
    quarter = 0.25 * _SLICE * float(slices.mobility_peak)
    return envelopes.only(((away >= -quarter) & (away < quarter)).astype(np.uint8))


def mobility_index(mass: np.ndarray, charge: np.ndarray) -> np.ndarray:
    """What 1/K0 of an ion mostly depends on: its surface per charge."""
    return np.asarray(mass, dtype=np.float64) ** (2.0 / 3.0) / np.maximum(1, charge)


class Cells:
    """Isolation cells of a run that measures mobility: a range of m/z and a range of mobilities, visited once per cycle."""

    def __init__(self, lower: np.ndarray, upper: np.ndarray, mobility_lo: np.ndarray, mobility_hi: np.ndarray, scans: np.ndarray, minute: np.ndarray) -> None:
        key = np.round(np.column_stack([lower, upper, 100.0 * mobility_lo, 100.0 * mobility_hi]), 1)
        cell, of_scan = np.unique(key, axis=0, return_inverse=True)
        self.scans, bounds = [], []
        for k in range(cell.shape[0]):
            mine = np.flatnonzero(of_scan.ravel() == k)
            if mine.size >= 3:
                self.scans.append(scans[mine[np.argsort(minute[mine], kind="stable")]].astype(np.int32))
                bounds.append([float(np.median(v[mine])) for v in (lower, upper, mobility_lo, mobility_hi)])
        self.lower, self.upper, self.mobility_lo, self.mobility_hi = np.array(bounds, dtype=np.float64).reshape(-1, 4).T

    def assign(self, mz: np.ndarray, window: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
        """Entries by cell, as offsets and a list. An entry goes to the cell that covers most of its mobility window, and among equals to the one in which its
        precursor is farthest from the edge; without a window it goes to every cell that its m/z allows."""
        order = np.argsort(mz, kind="stable")
        first, last = np.searchsorted(mz[order], self.lower, side="left"), np.searchsorted(mz[order], self.upper, side="left")
        members = [order[a:b] for a, b in zip(first, last)]
        if window is not None:
            best, home = np.zeros(mz.size), np.full(mz.size, -1, dtype=np.int64)
            for k, m in enumerate(members):
                lo, hi = window[0][m].astype(np.float64), np.minimum(window[1][m].astype(np.float64), 9.0)
                cover = np.clip(np.minimum(hi, self.mobility_hi[k]) - np.maximum(lo, self.mobility_lo[k]), 0.0, None) / np.maximum(hi - lo, 1e-9)
                edge = np.minimum(mz[m] - self.lower[k], self.upper[k] - mz[m]) / (self.upper[k] - self.lower[k])
                worth = np.where(cover > 0.0, np.round(cover, 2) + 1e-3 * edge, 0.0)
                better = worth > best[m]
                best[m[better]], home[m[better]] = worth[better], k
            members = [m[home[m] == k] for k, m in enumerate(members)]
        offset = np.concatenate([[0], np.cumsum([m.size for m in members])]).astype(np.int64)
        return offset, (np.concatenate([np.sort(m) for m in members]) if members else np.empty(0)).astype(np.int32)


def whole_pairs(offset: np.ndarray, entry: np.ndarray, pair_of: np.ndarray, n_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    """Only pairs of which every member has a cell."""
    seen = np.zeros(pair_of.size, dtype=bool)
    seen[entry] = True
    whole = np.bincount(pair_of[seen], minlength=n_pairs) == np.bincount(pair_of, minlength=n_pairs)
    keep = whole[pair_of[entry]]
    return np.concatenate([[0], np.cumsum(keep)])[offset].astype(np.int64), entry[keep]


def one_list_per_entry(hits: dict[str, np.ndarray], most: int) -> dict[str, np.ndarray]:
    """Candidates of entries that were looked for in several cells, ranked together."""
    entry = hits["prec_idx"]
    order = np.lexsort((-hits["rank_score"], entry))
    entry = entry[order]
    start = np.maximum.accumulate(np.where(np.concatenate([[True], entry[1:] != entry[:-1]]), np.arange(entry.size), 0))
    rank = np.arange(entry.size) - start
    keep = order[rank < most]
    return {k: (rank[rank < most].astype(np.int32) if k == "peak_rank" else v[keep]) for k, v in hits.items()}

"""Quantities from isobaric labels (TMT), freed of neighbouring channels and of co-isolated peptides.

Reporter ions look the same for every peptide in the isolation window, and a label with one heavy isotope too many or too few
shows up in a neighbouring channel. What the run itself shows is enough to solve for both:

- A label that loses its reporter ion with its carbonyl group leaves the rest of the precursor behind, with one charge less.
  Peptides that were isolated with it have other masses, so these complement ions show the composition of the peptide alone, by
  whole mass units. They also show how many precursors with heavy isotopes the isolation window lets pass.
- Spectra of the same protein should agree. How far each falls short of the others tells how much of its signal is foreign.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

from . import _cupella_ext as ext
from .calibration import MassCalibration

_C13, _CO, _PROTON = 1.00335483507, 27.99491461957, 1.007276466621
_NATURAL_C, _NATURAL_N = 0.0107, 0.00364        # natural 13C and 15N
_LIGHT_C = 0.0076                               # 12C left at a labelled position, and 14N by reagent family (mean of the certificates of five lots)
_LIGHT_N = {"tmt": 0.001, "tmtpro": 0.0085}
_HEAVY_PER_DA = 0.000528                        # heavy isotopes expected per Da of an average peptide
_HEAVY_PER_LABEL = 8 * _NATURAL_C + _NATURAL_N  # and in a label, which has eight carbon atoms and one nitrogen atom that are not labelled
_HEAVY_CARBONYL = {                             # channels whose carbonyl group is 13C
    "tmt": {"126", "127N", "128C", "129N", "129C", "130N"},
    "tmtpro": {"126", "127N", "131C", "132N", "132C", "133N"},
}
_DEFAULT_HALF_WIDTH = 0.7                       # isolation half width (Th) when the file does not state it
_SHIFTS = np.arange(-3, 8)                      # precursors by mass units above the monoisotopic one
_ENOUGH = 50                                    # spectra with complement ions that a run needs to be calibrated by them
_UNSEEN = np.array([1.0, 0.05, 0.05])           # signal in the isolation window if no survey scan shows it: nearly all from the precursor


# ---------------------------------------------------------------------------------------------------------------- neighbouring channels

def channel_atoms(channel: str) -> tuple[int, int]:
    """13C and 15N atoms in the reporter ion of a channel."""
    unit, n15 = int(channel[:3]) - 126, int(channel.endswith("N") or channel == "131")
    return unit - n15, n15


def reporter_isotopes(c13: int, n15: int, family: str) -> dict[tuple[int, int], float]:
    """Reporter ions (eight C, one N) with (13C, 15N) too many or too few, relative to the right ones, from natural isotopes at the
    positions that are not labelled and light ones left at those that are."""
    def some(n: int, p: float, k: int) -> float:
        return comb(n, k) * p ** k * (1.0 - p) ** (n - k)
    out: dict[tuple[int, int], float] = {}
    for up in range(min(2, 8 - c13) + 1):
        for down in range(min(2, c13) + 1):
            for n, p in ((0, 1.0 - (_LIGHT_N[family] if n15 else _NATURAL_N)), (-1 if n15 else 1, _LIGHT_N[family] if n15 else _NATURAL_N)):
                out[(up - down, n)] = out.get((up - down, n), 0.0) + some(8 - c13, _NATURAL_C, up) * some(c13, _LIGHT_C, down) * p
    main = out.pop((0, 0))
    return {shift: p / main for shift, p in out.items()}


def read_impurities(table: str | Path | pd.DataFrame) -> dict[str, dict[tuple[int, int], float]]:
    """The isotope table of a reagent lot: a row per channel and a column per shift, in percent of the main reporter ion.

    Columns are named as on the certificates: -2x13C, -13C-15N, -13C, -15N, +15N, +13C, +15N+13C, +2x13C, or -2, -1, +1, +2 for 13C."""
    frame = table if isinstance(table, pd.DataFrame) else pd.read_csv(table, sep=None, engine="python", dtype=str)
    shifts: dict[Any, tuple[int, int]] = {}
    for column in frame.columns:
        name = re.sub(r"[\s%]", "", str(column))
        found = re.findall(r"([+-])(?:(\d)x)?(13C|15N)", name)
        if found and "".join(f"{s}{n}{'x' if n else ''}{i}" for s, n, i in found) == name:
            shifts[column] = tuple(sum(int(s + (n or "1")) for s, n, i in found if i == isotope) for isotope in ("13C", "15N"))      # type: ignore[assignment]
        elif re.fullmatch(r"[+-][12]", name):
            shifts[column] = (int(name), 0)
    out: dict[str, dict[tuple[int, int], float]] = {}
    for _, row in frame.iterrows():
        label = next((m.group(0) for c in frame.columns if c not in shifts and (m := re.search(r"1[23]\d[NC]?", str(row[c])))), None)
        if label is None:
            continue
        numbers = {shift: re.search(r"\d+(?:\.\d+)?", str(row[c])) for c, shift in shifts.items()}
        out[label.replace("126C", "126")] = {shift: float(m.group(0)) / 100.0 for shift, m in numbers.items() if m and float(m.group(0)) > 0.0}
    if not shifts or not out:
        raise ValueError("The table of isotopic impurities needs a row per channel (126, 127N, ...) and columns such as -13C, +13C or -1, +1")
    return out


def neighbour_matrices(channels: list[str], family: str, lot: dict[str, dict[tuple[int, int], float]] | None = None) -> np.ndarray:
    """[k + 3, j, i]: signal of label i in channel j from precursors that are k mass units heavier than they should be, relative to channel i."""
    at = {channel_atoms(c): j for j, c in enumerate(channels)}
    out = np.zeros((7, len(channels), len(channels)))
    out[3] = np.eye(len(channels))
    if lot is not None and (missing := [c for c in channels if c not in lot and not (c == "131" and "131N" in lot)]):
        raise ValueError(f"The table of isotopic impurities has no row for {', '.join(missing)}")
    for i, channel in enumerate(channels):
        c13, n15 = channel_atoms(channel)
        shifts = reporter_isotopes(c13, n15, family) if lot is None else lot.get(channel, lot.get("131N", {}))
        for (c, n), share in shifts.items():
            if (j := at.get((c13 + c, n15 + n))) is not None and abs(c + n) <= 3:
                out[c + n + 3, j, i] += share
    return out


# ------------------------------------------------------------------------------------------------------------------- signals of a run

@dataclass
class LabelSignals:
    """What a run shows of the labels of its matches (rows)."""
    reporter: np.ndarray            # by channel
    complement: np.ndarray          # complement ions by mass units lost beyond a light reporter ion and carbonyl group (`places`)
    survey: np.ndarray              # signal in the isolation window: of the precursor, of others, and what may hide below the threshold
    offset: np.ndarray              # monoisotopic m/z against the centre of the isolation window (Th)
    half: np.ndarray                # half width of the isolation window (Th)
    heavy: np.ndarray               # heavy isotopes expected in the precursor without a reporter ion
    charge: np.ndarray
    labels: np.ndarray              # number of labels


def places(channels: list[tuple[str, float]], family: str) -> tuple[np.ndarray, np.ndarray]:
    """Mass that a label loses beyond the light reporter ion and carbonyl group, for every channel, and its whole mass units."""
    lost = np.array([mz - channels[0][1] + _C13 * (name in _HEAVY_CARBONYL[family]) for name, mz in channels])
    return lost, np.rint(lost).astype(np.int64)


def family_of(tag_mass: float) -> str:
    return "tmt" if tag_mass < 250.0 else "tmtpro"


def read_signals(run: Any, meta: dict[str, Any], matches: pd.DataFrame, reporter: np.ndarray, channels: list[tuple[str, float]], tag_mass: float, cal: MassCalibration, n_threads: int) -> LabelSignals:
    spec, z = matches["spec_idx"].to_numpy(dtype=np.int32), matches["charge"].to_numpy(dtype=np.int32)
    mass = matches["calc_mass"].to_numpy(dtype=np.float64)
    labels = matches["sequence"].astype(str).str.count("K").to_numpy(dtype=np.int64) + 1
    lost, place = places(channels, family_of(tag_mass))
    first = lost[place == 1] - _C13                                                  # place 0: precursors with one heavy isotope
    ends = np.array([(first.min(), first.max())] + [(lost[place == k].min(), lost[place == k].max()) if (place == k).any() else (np.nan, np.nan) for k in range(1, int(place.max()) + 1)])
    shift = 1.0 + (cal.frag_shift_ppm * 1e-6 if cal.is_high_res_ms2 else 0.0)
    left = np.maximum(z - 1, 1)
    whole = mass + z * _PROTON - channels[0][1] - _CO
    tolerance = whole / left * cal.frag_tol_ppm * 1e-6 if cal.is_high_res_ms2 else np.full(z.size, cal.frag_tol_da)
    centre = (whole[:, None, None] - ends) / left[:, None, None] * shift + (0.0 if cal.is_high_res_ms2 else cal.frag_shift_da)
    apart = (z > 1) & (2.0 * tolerance + np.nanmax(ends[:, 1] - ends[:, 0]) / left < _C13 / left)      # neighbouring places do not overlap
    lo, hi = centre[:, :, 1] - tolerance[:, None], centre[:, :, 0] + tolerance[:, None]
    empty = ~apart[:, None] | ~np.isfinite(lo)
    complement = np.asarray(ext.intensity_between(run, spec, np.where(empty, 1.0, lo), np.where(empty, 0.0, hi), n_threads))
    mono = (mass / z + _PROTON) * (1.0 + cal.pre_shift_ppm * 1e-6)
    survey = np.asarray(ext.window_signals(run, spec, mono, z, cal.pre_tol_ppm, n_threads))
    below, above = meta["iso_lower"][spec].astype(np.float64), meta["iso_upper"][spec].astype(np.float64)
    stated = np.isfinite(below) & np.isfinite(above) & (above > below)
    middle = np.where(stated, 0.5 * (below + above), meta["precursor_mz"][spec])
    half = np.where(stated, 0.5 * (above - below), _DEFAULT_HALF_WIDTH)
    heavy = _HEAVY_PER_DA * np.maximum(0.0, mass - labels * tag_mass) + (labels - 0.5) * _HEAVY_PER_LABEL
    return LabelSignals(np.asarray(reporter, dtype=np.float64), complement, survey, mono - middle, half, heavy, z, labels)


# --------------------------------------------------------------------------------------------------------------------- isolation window

def _isotope_share(heavy: np.ndarray, n: int) -> np.ndarray:
    """Probability of 0 to n - 1 heavy isotopes (rows x n)."""
    k = np.arange(n)
    return np.exp(-heavy)[:, None] * heavy[:, None] ** k / np.cumprod(np.maximum(k, 1), dtype=np.float64)


def _lower(average: np.ndarray, n: int) -> np.ndarray:
    """Average composition by place as precursors with 0 to n - 1 heavy isotopes show it (n x places): so many places lower."""
    return np.array([np.append(average[k:], np.zeros(min(k, average.size))) for k in range(n)])


def transmission(s: LabelSignals, use: np.ndarray, average: np.ndarray, step: float = 0.1) -> np.ndarray:
    """How many precursors pass the isolation window that are `_SHIFTS` mass units heavier than the monoisotopic one, relative to its centre.

    The transmission falls with the distance from the centre. Its shape is read off from the complement ions of the matches `use`: `average`, the
    composition of the reporter ions by place, appears in them k places lower for precursors with k heavy isotopes."""
    distance = np.abs(s.offset[:, None] + _SHIFTS * _C13 / s.charge[:, None])
    half = float(np.median(s.half))
    knots = np.arange(0.0, half + 0.6 + step, step)

    def falling(d: np.ndarray) -> np.ndarray:                   # one up to a knot, zero from the next
        return np.clip((knots + step - d[..., None]) / step, 0.0, 1.0)

    box = np.zeros(knots.size)
    box[int(np.argmin(np.abs(knots + 0.5 * step - half)))] = 1.0
    signal, share, lower = s.complement.sum(axis=1), _isotope_share(s.heavy, 4), _lower(average, 4)
    use = use[signal[use] > 0.0]
    seen, model = [], []
    for z in np.unique(s.charge[use]):
        rows = use[s.charge[use] == z]
        if use.size >= _ENOUGH:
            w = signal[rows] / signal[use].sum()
            seen.append(s.complement[rows].sum(axis=0) / signal[use].sum())
            model.append(np.einsum("s,sk,ski,kj->ji", w, share[rows], falling(distance[rows][:, 3:7]), lower))
    form = box
    if seen:
        for _ in range(20):
            scale = [x.sum() / max(1e-12, float((m @ form).sum())) for x, m in zip(seen, model)]
            a = np.vstack([m * c for m, c in zip(model, scale)] + [0.03 * np.eye(knots.size)])
            new = nnls(a, np.concatenate([*seen, 0.03 * box]))[0]
            new = new / max(1e-12, new.sum())
            if np.abs(new - form).max() < 1e-4:
                break
            form = 0.5 * (form + new)
    return np.maximum(falling(distance) @ form, 1e-6)


def free_of_neighbours(reporter: np.ndarray, passed: np.ndarray, heavy: np.ndarray, foreign: np.ndarray, neighbours: np.ndarray, block: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Reporter signals without what other channels put into them: the solution of the linear equations (may be negative), and the best one
    without negative signals.

    A label with k isotopes too many makes its precursor k mass units heavier, so it only counts as far as the isolation window lets such
    precursors pass, against those with the right label. Of precursors that lie anywhere in the window, the share `foreign`, all pass alike."""
    share = _isotope_share(heavy, 5)
    right = (share * passed[:, 3:8]).sum(axis=1)
    weight = np.column_stack([(share * passed[:, 3 + k:8 + k]).sum(axis=1) for k in range(-3, 4)]) / right[:, None]
    weight = foreign[:, None] + (1.0 - foreign[:, None]) * weight
    free, positive = np.empty_like(reporter), np.empty_like(reporter)
    for a in range(0, reporter.shape[0], block):
        rows = slice(a, a + block)
        mix = np.einsum("sk,kji->sji", weight[rows], neighbours)
        x = np.linalg.solve(mix, reporter[rows][:, :, None])[:, :, 0]
        free[rows] = x
        low = np.flatnonzero((x < 0.0).any(axis=1))
        y = np.maximum(x, 0.0)
        if low.size:                                            # coordinate descent to the least squares solution with y >= 0
            square, goal = np.einsum("sji,sjk->sik", mix[low], mix[low]), np.einsum("sji,sj->si", mix[low], reporter[rows][low])
            v = y[low]
            for _ in range(30):
                for i in range(v.shape[1]):
                    v[:, i] = np.maximum(0.0, v[:, i] + (goal[:, i] - np.einsum("si,si->s", square[:, i], v)) / square[:, i, i])
            y[low] = v
        positive[rows] = y
    return free, positive


# ------------------------------------------------------------------------------------------------------------------ co-isolated peptides

class Levels:
    """Spectra (rows) under precursors under proteins, and sums over them."""

    def __init__(self, protein: np.ndarray, precursor: np.ndarray) -> None:
        self.order = np.lexsort((precursor, protein))
        g, p = protein[self.order], precursor[self.order]
        self.first_p = np.flatnonzero(np.concatenate(([True], (g[1:] != g[:-1]) | (p[1:] != p[:-1]))))
        of_p = g[self.first_p]
        self.first_g = np.flatnonzero(np.concatenate(([True], of_p[1:] != of_p[:-1])))
        self.protein = of_p[self.first_g]                                       # code of every protein
        self.of_p = np.repeat(np.arange(self.first_g.size), np.diff(np.append(self.first_g, of_p.size)))
        self.p = np.empty(g.size, dtype=np.int64)                               # precursor and protein of every row
        self.p[self.order] = np.repeat(np.arange(self.first_p.size), np.diff(np.append(self.first_p, g.size)))
        self.g = self.of_p[self.p]

    def precursors(self, x: np.ndarray) -> np.ndarray:
        return np.add.reduceat(x[self.order], self.first_p, axis=0)

    def proteins(self, y: np.ndarray) -> np.ndarray:
        return np.add.reduceat(y, self.first_g, axis=0)

    def others(self, y: np.ndarray) -> np.ndarray:
        """Sum over the other precursors of the protein, for every precursor."""
        return self.proteins(y)[self.of_p] - y


def _noise(square: np.ndarray, dof: int, total: np.ndarray) -> np.ndarray:
    """Variance per degree of freedom of rows with these squared lengths, as a / total + c, fitted to medians."""
    bins = [b for b in np.array_split(np.argsort(total, kind="stable"), min(20, max(1, total.size // 25))) if b.size]
    x = np.array([[float(np.median(1.0 / total[b])), 1.0] for b in bins])
    y = np.array([float(np.median(square[b])) for b in bins]) / (dof * _median_of_chi_square(dof))
    w = 1.0 / np.maximum(y, 1e-12)
    a, c = nnls(x * w[:, None], y * w)[0]
    return np.maximum(a / total + c, 1e-9)


def _median_of_chi_square(dof: Any) -> Any:
    return (1.0 - 2.0 / (9.0 * dof)) ** 3               # per degree of freedom (Wilson and Hilferty)


def _per_channel(composition: np.ndarray, root: np.ndarray) -> np.ndarray:
    """Variance of the channels of a composition (in units of `root`) if every signal is off by a share of itself: b^2 (1 - 2 b + |b|^2) for shares b,
    as they sum to one."""
    b = np.maximum(composition, 0.0) * root
    b = b / b.sum()
    return np.where(root > 0.0, (b / np.where(root > 0.0, root, 1.0)) ** 2 * (1.0 - 2.0 * b + (b ** 2).sum()), 0.0)


@dataclass
class Noise:
    """Why spectra of a protein differ, as variances per channel: counting noise, `counting` / total, and compositions of peptides and of foreign
    signal that are not quite those of the protein and of the run, by a share of every signal whose square is `relative`."""
    counting: float
    relative: float
    even: np.ndarray                # counting noise by channel: 1 - b for a share b
    own: np.ndarray                 # `_per_channel` of the typical protein
    foreign: np.ndarray             # and of foreign signal

    def of_spectra(self, total: np.ndarray, t: np.ndarray) -> np.ndarray:
        return self.counting / total[:, None] * self.even + self.relative * ((t ** 2)[:, None] * self.own + ((1.0 - t) ** 2)[:, None] * self.foreign)

    def learn(self, square: np.ndarray, known: np.ndarray, total: np.ndarray, t: np.ndarray) -> None:
        """`square`: squared distances of spectra from the other precursors of their protein, whose own variances are `known` (by channel). The fit
        is to medians, in bins of the total and the own share."""
        terms = np.column_stack([self.even.sum() / total, t ** 2 * self.own.sum() + (1.0 - t) ** 2 * self.foreign.sum()])
        by_total = np.array_split(np.argsort(total, kind="stable"), min(10, max(1, total.size // 100)))
        bins = [b for part in by_total for b in np.array_split(part[np.argsort(t[part], kind="stable")], min(5, max(1, part.size // 25)))]
        x, size = np.array([terms[b].mean(axis=0) for b in bins]), np.sqrt([float(b.size) for b in bins])
        more = known.sum(axis=1)
        for _ in range(10):
            variance = self.of_spectra(total, t) + known
            model = variance.sum(axis=1)
            usual = model * _median_of_chi_square(model ** 2 / (variance ** 2).sum(axis=1))
            level = np.array([model[b].mean() for b in bins])
            found = level * np.array([float(np.median(square[b] / usual[b])) for b in bins]) - np.array([more[b].mean() for b in bins])
            a, c = nnls(x * (size / level)[:, None], found * size / level)[0]
            self.counting, self.relative = max(a, 0.01 * float(np.median(model * total)) / self.even.sum()), c


def survey_terms(survey: np.ndarray, kind: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """log(foreign / own reporter signal) as the survey scans suggest it, and what may be wrong with it: terms (rows x terms) with the standard
    deviations expected of their factors. Peptides of every `kind` may give more or fewer reporter ions than others, the odds may grow more slowly
    than the signals say, and signals below the threshold may be more or fewer than assumed."""
    own, other, hidden = survey.T
    foreign = np.maximum(0.0, other) + np.maximum(0.0, hidden)
    guess = np.log(np.maximum(foreign, 1e-12) / np.maximum(own, 1e-12))
    below = np.where(foreign > 0.0, np.maximum(0.0, hidden) / np.maximum(foreign, 1e-300), 0.0)
    kinds = [kind == k for k in range(int(kind.max()) + 1)]
    terms = np.column_stack([*kinds, guess - np.median(guess), below - np.median(below)]).astype(np.float64)
    return guess, terms, np.array([*np.ones(len(kinds)), 0.5, 1.0])


@dataclass
class ForeignShare:
    share: np.ndarray               # of the reporter signal of a spectrum that is not from its peptide
    typical: np.ndarray             # composition of the typical protein
    root: np.ndarray                # unit of deviations from it, by channel: square root of the average signal, so that noise is alike everywhere
    deviation: np.ndarray           # of every spectrum (channels) without its foreign signal: 1 - share times that of its peptide
    total: np.ndarray               # signal of every spectrum
    noise: Noise | None             # None if too few proteins have several precursors to tell
    levels: Levels
    info: dict[str, Any]


def _weights(levels: Levels, total: np.ndarray, t: np.ndarray, noise: Noise) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weight of every spectrum in its precursor (for the deviation divided by t), their sums, and the weights of every precursor in its protein, by
    channel. What the spectra of a precursor have in common, its peptide and its neighbours, does not average out over them."""
    weight = t ** 2 * total / noise.counting
    within = levels.precursors(weight)[:, None]
    foreign = levels.precursors(weight * (1.0 / t - 1.0) ** 2)[:, None] / within
    return weight, within, 1.0 / (noise.even / within + noise.relative * (noise.own + foreign * noise.foreign))


def _compositions(y: np.ndarray, start: np.ndarray, width: np.ndarray, t: np.ndarray, w: np.ndarray, levels: Levels) -> tuple[np.ndarray, np.ndarray]:
    """Composition of foreign signal, and of the typical protein.

    Spectra `y` of a protein are 1 - t times the first and t times the composition of the protein. The first comes from differences between spectra
    of the same protein, whatever that is made of: it is what they approach as t falls (`start`, give or take `width`, if they do not tell)."""
    t = t[:, None]
    size = levels.proteins(levels.precursors(w * t * t))

    def within(x: np.ndarray) -> np.ndarray:                    # without what a multiple of t explains in each protein
        return x - t * (levels.proteins(levels.precursors(w * t * x)) / size)[levels.g]

    part, known = w * within(1.0 - t), width ** -2.0
    foreign = ((part * within(y)).sum(axis=0) + known * start) / ((part * (1.0 - t)).sum(axis=0) + known)
    return foreign, np.median(levels.proteins(levels.precursors(w * t * (y - (1.0 - t) * foreign))) / size, axis=0)


def _complement_deviations(ions: np.ndarray, expected: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deviations of complement ions from the composition by place that is expected, their unit (as for channels) and their variance."""
    seen = expected > 1e-4
    expected = np.where(seen, expected, 0.0)
    expected /= expected.sum(axis=1, keepdims=True)
    ions = np.where(seen, ions, 0.0)
    signal = ions.sum(axis=1)
    has = signal > 0.0
    unit = np.where(seen, 1.0 / np.sqrt(np.maximum(expected, 1e-300)), 0.0)
    c = np.where(has[:, None], (ions / np.maximum(signal, 1e-300)[:, None] - expected) * unit, 0.0)
    noise = np.full(signal.size, np.inf)
    if has.sum() >= _ENOUGH:
        noise[has] = _noise((c[has] ** 2).sum(axis=1), max(1, int(np.median(seen[has].sum(axis=1))) - 1), signal[has])
    return c, unit, noise


def foreign_share(reporter: np.ndarray, measured: np.ndarray, guess: np.ndarray, terms: np.ndarray, width: np.ndarray, protein: np.ndarray, precursor: np.ndarray, complement: np.ndarray, kernel: np.ndarray,
                  place: np.ndarray, rounds: int = 40, tolerance: float = 0.01) -> ForeignShare:
    """Foreign share f of every spectrum, with log(f / (1 - f)) = guess + terms x factors, and these factors from compositions alone.

    What was isolated with a peptide is a mixture of many others, with one composition for the whole run (`_compositions`). Without it a spectrum
    deviates from the typical protein t = 1 - f times as much as its peptide does. Its product with an independent spectrum of the same protein is
    t |peptide|^2 on average, whatever the noise, and products of the other precursors of the protein, all pairs of them, give |peptide|^2. This
    settles t but for a scale, about which only the law above tells something. The scale comes from products with complement ions, which deviate as
    much as the peptide: `complement` by place, as `kernel` (rows x 4) lowers it for heavy isotopes. `width` are the standard deviations expected
    of the factors, of which the last but one is the logarithm of an exponent."""
    total, noisy = reporter.sum(axis=1), measured.sum(axis=0) / measured.sum()
    root, live = np.sqrt(noisy), noisy > 0.0
    unit = np.where(live, 1.0 / np.where(live, root, 1.0), 0.0)
    y, average = reporter / total[:, None] * unit, reporter.sum(axis=0) / total.sum() * unit
    dof = max(1, int(live.sum()) - 1)
    levels = Levels(protein, precursor)
    several = np.flatnonzero(np.bincount(levels.of_p)[levels.g] > 1)
    if several.size < _ENOUGH or live.sum() < 2:
        return ForeignShare(np.zeros(total.size), average * root, root, y - average, total, None, levels, {})

    onto = np.zeros((root.size, complement.shape[1]))           # deviation of channels to composition by place
    onto[np.arange(root.size), place] = root
    shape = _per_channel(average, root)
    usual = 0.5 * float(np.median(((y - average) ** 2).sum(axis=1)))
    noise = Noise(usual / dof * float(np.median(total)), usual / shape.sum(), 1.0 - noisy, shape, shape)

    def deviations(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        foreign, typical = _compositions(y, average, np.maximum(root, 1e-9), t, 1.0 / noise.of_spectra(total, t), levels)
        noise.own, noise.foreign = _per_channel(typical, root), _per_channel(foreign, root)
        return y - (1.0 - t)[:, None] * foreign - t[:, None] * typical, typical

    def own_share(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -7.0, 7.0)
        return 1.0 / (1.0 + np.exp(np.clip(guess + terms @ np.where(is_power, np.expm1(x), x), -7.0, 7.0)))

    def slopes(x: np.ndarray) -> np.ndarray:                    # of the own share, by factor
        t = own_share(x)
        return terms * np.where(is_power, np.exp(np.clip(x, -7.0, 7.0)), 1.0) * (t * (1.0 - t))[:, None]

    def pairs(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, ...]:
        """For every precursor all ordered pairs of others in its protein: one stands for the peptide, the other for what a spectrum is compared
        with. Mean of the sums `x` over the first, its variance, and the weight of a pair."""
        rest, w_rest = levels.others(x), levels.others(w)
        per = np.where(enough, 1.0 / np.where(enough, w_rest ** 2 - levels.others(w ** 2), 1.0), 0.0)
        return (w_rest * rest - levels.others(w * x)) * per, np.where(enough, w_rest * per, 1.0), per

    is_power, prior = np.arange(width.size) == width.size - 2, width ** -2.0
    n_precursors = np.bincount(levels.of_p)[levels.of_p]
    enough = (n_precursors > 2)[:, None]
    theta, factor, error, power, steps = np.zeros(width.size), 1.0, np.inf, 0.1, 0
    for steps in range(1, rounds + 1):
        t = own_share(theta)
        d, typical = deviations(t)
        c, unit_c, noise_c = _complement_deviations(complement, kernel @ _lower(np.maximum(typical, 0.0) @ onto, 4))
        weight, within, w = _weights(levels, total, t, noise)
        mean = levels.precursors((weight / t)[:, None] * d) / within
        # how far spectra are from the other precursors of their protein
        p, t_ = levels.p[several], t[several][:, None]
        w_rest = levels.others(w)[p]
        noise.learn(((d[several] - t_ * levels.others(w * mean)[p] / w_rest) ** 2).sum(axis=1), t_ ** 2 / w_rest, total[several], t[several])
        z, v, per = pairs(w * mean, w)
        square = (levels.others(w * mean) ** 2 - levels.others((w * mean) ** 2)) * per
        for _ in range(20):                                     # mean square of the deviations of peptides, as a share of every signal
            u = np.where(enough, (power * noise.own + v) ** -2.0, 0.0) / n_precursors[:, None]
            power = max(1e-9, float((u * noise.own * square).sum() / max(1e-300, (u * noise.own ** 2).sum())))
        # factor between these deviations and those of complement ions
        use = np.flatnonzero(enough[levels.p, 0] & np.isfinite(noise_c))
        factor, error = 1.0, np.inf
        if use.size:
            p, n_place = levels.p[use], complement.shape[1]
            w1 = 1.0 / ((1.0 / w) @ noisy)[:, None]
            x1 = w1 * (mean @ onto)
            z1, v1, per1 = pairs(x1, w1)
            r1 = levels.others(x1)
            both = (r1[:, :, None] * r1[:, None, :] - levels.others(x1[:, :, None] * x1[:, None, :])) * per1[:, :, None]
            view, length = np.zeros((use.size, n_place)), np.zeros(use.size)
            for k in range(min(4, n_place)):
                view[:, :n_place - k] += kernel[use, k:k + 1] * z1[p, k:]
                for q in range(min(4, n_place)):
                    j = np.arange(n_place - max(k, q))
                    length += kernel[use, k] * kernel[use, q] * (unit_c[use][:, j] ** 2 * both[p][:, j + k, j + q]).sum(axis=1)
            u = 1.0 / ((v1[p, 0] + power * float(noise.own @ noisy)) * (noise_c[use] + noise.relative * float(noise.own @ noisy) + v1[p, 0]))
            up = np.bincount(levels.g[use], u * (c[use] * unit_c[use] * view).sum(axis=1), levels.protein.size)
            down = np.bincount(levels.g[use], u * length, levels.protein.size)
            if up.sum() > 0.0 and down.sum() > 0.0:
                factor = float(up.sum() / down.sum())
                error = float(np.sqrt(((up - factor * down) ** 2).sum()) / up.sum())
        # least squares for t, with the deviation of the peptide e z and its square e^2 square; e is `factor`, give or take its error. As z rests on
        # the last shares, e becomes 1 in the end; that it stays near 1 on the way only steadies the steps
        vz = v[levels.p]
        u = np.where(enough[levels.p], power * noise.own / ((vz + power * noise.own) * (noise.of_spectra(total, t) + t[:, None] ** 2 * vz)), 0.0)
        g2, g1 = (u * square[levels.p]).sum(axis=1), (u * d * z[levels.p]).sum(axis=1)
        known, level = 1.0 / (error ** 2 + 1e-6), float(np.log(factor))
        by, off = slopes(theta), g2 * t - g1                    # proteins, not spectra, are independent, which weakens the evidence
        score = levels.proteins(levels.precursors(by * off[:, None]))
        over = max(1.0, float(np.median((score ** 2).sum(axis=0) / np.maximum((by ** 2 * g2[:, None]).sum(axis=0), 1e-300))))

        def risk(x: np.ndarray) -> tuple[float, np.ndarray]:
            t, e = own_share(x[:-1]), float(np.exp(np.clip(x[-1], -5.0, 5.0)))
            off = (e * g2 * t - g1) * e / over
            value = float((0.5 * e * g2 * t ** 2 - g1 * t).sum()) * e / over + 0.5 * (float((prior * x[:-1] ** 2).sum()) + known * (x[-1] - level) ** 2 + x[-1] ** 2)
            return value, np.append(prior * x[:-1] - slopes(x[:-1]).T @ off, float((off * t).sum()) + known * (x[-1] - level) + x[-1])

        found = minimize(risk, np.append(theta, 0.0), jac=True, method="BFGS", options={"maxiter": 200, "gtol": 1e-6}).x[:-1]
        moved = float(np.abs(found - theta).max())
        theta = theta + min(1.0, 5.0 / steps) * (found - theta)   # shorter steps for a run that swings
        if moved < tolerance:
            break
    share = 1.0 - own_share(theta)
    d, typical = deviations(1.0 - share)
    info = {"terms": np.round(theta, 3).tolist(), "factor": round(factor, 3), "factor_error": round(error, 3) if np.isfinite(error) else None, "rounds": steps,
            "noise": {"counting": round(noise.counting, 3), "relative": round(float(np.sqrt(noise.relative)), 4)}}
    return ForeignShare(share, typical * root, root, d, total, noise, levels, info)


# ---------------------------------------------------------------------------------------------------------------------------- proteins

def protein_deviation(fit: ForeignShare) -> tuple[np.ndarray, np.ndarray]:
    """Deviation of every protein (in the order of `fit.levels.protein`) from the typical composition, and its variance (NaN if the run does not tell
    its noise; the deviation is then that of the summed signals).

    Some precursors are off by far more than usual: wrong matches, or a neighbour that dominates the spectrum. How much too small a variance may be
    is a mixture of `scale`, in the shares that make the distances between precursors of a protein most likely, and precursors that disagree with
    the others count less. What counts is the direction of a deviation: an error in the foreign share only changes its length."""
    t, levels = 1.0 - fit.share, fit.levels
    if fit.noise is None:
        mean = levels.proteins(levels.precursors((t * fit.total)[:, None] * fit.deviation)) / levels.proteins(levels.precursors(t ** 2 * fit.total))[:, None]
        return mean, np.full(mean.shape, np.nan)
    weight, within, w = _weights(levels, fit.total, t, fit.noise)
    x = levels.precursors((weight / t)[:, None] * fit.deviation) / within
    dof = max(1, int((fit.root > 0.0).sum()) - 1)
    scale = 2.0 ** np.arange(11)
    odds, trust = np.full(scale.size, 1.0 / scale.size), np.ones(w.shape[0])
    several = np.bincount(levels.of_p)[levels.of_p] > 1
    mine, usual = x[several], (1.0 / w[several]).mean(axis=1, keepdims=True)
    for _ in range(100):
        now = trust[:, None] * w
        w_rest = levels.others(now)[several]
        rest, noise = levels.others(now * x)[several] / w_rest, (1.0 / w_rest).mean(axis=1)
        length = np.maximum((rest ** 2).sum(axis=1), 1e-300)
        across = (mine ** 2).sum(axis=1) - (mine * rest).sum(axis=1) ** 2 / length
        variance = usual * scale + (noise * np.maximum(0.0, 1.0 - dof * noise / length))[:, None]       # the noise of the others tilts the direction
        fit_ = -0.5 * max(1, dof - 1) * np.log(variance) - 0.5 * across[:, None] / variance + np.log(np.maximum(odds, 1e-300))
        r = np.exp(fit_ - fit_.max(axis=1, keepdims=True))
        r /= r.sum(axis=1, keepdims=True)
        last, odds = odds, r.mean(axis=0)
        trust[several] = (r / scale).sum(axis=1)
        if np.abs(odds - last).max() < 1e-4:
            break
    w = trust[:, None] * w
    total = levels.proteins(w)
    return levels.proteins(w * x) / total, 1.0 / total


@dataclass
class LabelQuantities:
    reporter: np.ndarray            # per match: reporter signals freed of neighbouring channels
    foreign: np.ndarray             # per match: share of them that co-isolated peptides gave (NaN without reporter ions)
    protein: np.ndarray             # codes of the proteins with a quantity
    amount: np.ndarray              # proteins x channels, positive: see `quantify_labels`
    error: np.ndarray               # standard error of log2(amount)
    info: dict[str, Any]


def quantify_labels(s: LabelSignals, confident: np.ndarray, protein: np.ndarray, precursor: np.ndarray, channels: list[tuple[str, float]], tag_mass: float, lot: dict[str, dict[tuple[int, int], float]] | None = None) -> LabelQuantities:
    """Quantities of one run. `confident`: matches that count for proteins; `protein` and `precursor`: codes of every match.

    What is left of a channel after the correction may be zero or less. So the logarithm is replaced by the arcsinh function, which stabilizes the
    variance: amounts are (y + sqrt(y^2 + e^2)) / 2 for an estimate y with the standard error e. That is y where it is well above e, and falls to
    e / 2 where nothing is seen."""
    names = [name for name, _ in channels]
    _, place = places(channels, family_of(tag_mass))
    neighbours = neighbour_matrices(names, family_of(tag_mass), lot)
    signal = s.reporter.sum(axis=1)
    lit, use = np.flatnonzero(signal > 0.0), np.flatnonzero(confident & (signal > 0.0))
    reporter, foreign = s.reporter.copy(), np.full(signal.size, np.nan)
    if use.size == 0:
        return LabelQuantities(reporter, foreign, np.zeros(0, dtype=np.int64), np.zeros((0, len(names))), np.zeros((0, len(names))), {})
    free = s.reporter.copy()
    seen = np.where(np.isfinite(s.survey), s.survey, _UNSEEN)
    s_tot = seen.sum(axis=1)
    expected = np.where(s_tot > 0.0, 1.0 - seen[:, 0] / np.maximum(s_tot, 1e-300), 0.0)
    for _ in range(2):                                          # the second time with the composition that the first gave
        average = np.bincount(place, np.maximum(free[use].sum(axis=0), 0.0), s.complement.shape[1])
        avg_s = float(average.sum())
        passed = transmission(s, use, average / avg_s if avg_s > 0.0 else np.full(average.size, 1.0 / max(1, average.size)))
        free[lit], reporter[lit] = free_of_neighbours(s.reporter[lit], passed[lit], s.heavy[lit], expected[lit], neighbours)
    total = free.sum(axis=1)
    lit, use = lit[total[lit] > 0.0], use[total[use] > 0.0]
    if use.size == 0:
        return LabelQuantities(reporter, foreign, np.zeros(0, dtype=np.int64), np.zeros((0, len(names))), np.zeros((0, len(names))), {})
    kinds = (np.clip(s.charge, 2, 4) - 2) * 2 + (s.labels > 1)
    kind = np.unique(kinds[use], return_inverse=True)[1]
    share = _isotope_share(s.heavy, 4) * passed[:, 3:7]
    sh_s = share.sum(axis=1, keepdims=True)
    share = np.where(sh_s > 0.0, share / np.maximum(sh_s, 1e-300), 1.0 / share.shape[1])
    fit = foreign_share(free[use], s.reporter[use], *survey_terms(seen[use], kind), protein[use], precursor[use], s.complement[use], share[use], place)
    foreign[use] = fit.share
    deviation, variance = protein_deviation(fit)
    own = np.bincount(fit.levels.g, (1.0 - fit.share) * total[use], fit.levels.protein.size)[:, None]
    y, e = own * (fit.typical + deviation * fit.root), own * np.sqrt(np.nan_to_num(variance)) * fit.root
    amount, error = 0.5 * (y + np.hypot(y, e)), np.where(np.isfinite(variance), e, np.nan) / np.maximum(np.hypot(y, e), 1e-300) / np.log(2.0)
    window = {f"{k:+d}": round(float(np.average(passed[use][:, k + 3], weights=signal[use])), 3) for k in (-1, 1, 2)}
    info = {**fit.info, "foreign_share": round(float(np.average(fit.share, weights=total[use])), 4), "isotopes_passed": window,
            "from_neighbours": round(float(1.0 - reporter[use].sum() / s.reporter[use].sum()), 4)}
    return LabelQuantities(reporter, foreign, fit.levels.protein, amount, error, info)

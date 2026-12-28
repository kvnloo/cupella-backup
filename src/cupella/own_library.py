"""A spectral library that a DIA run makes for itself.

1. A DIA spectrum is a fragment spectrum with a wide isolation window. Every isotope envelope that the survey scan shows
   inside the window is therefore searched against the whole spectrum, with the scores and the error control of DDA.
2. The peptides found at 1% error train two models of this run: retention time and fragment spectrum. Both are
   cross-fitted by peptide family, so what they say about a peptide never rests on that peptide.
3. Every target and paired decoy enters the library with its own predicted retention time and its twelve strongest
   predicted fragment ions, plus the direct-search evidence won near its apex.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from . import _cupella_ext as ext
from .calibration import MassCalibration, OofRtModel, calibrate_dda_mass, estimate_precursor_tolerance, fit_error_core
from .fdr import _decoy_share, assign_group_folds, sequence_cv_group_ids
from .library import MASS_PROTON, SpectralLibrary
from .mixture import mod_kind, model_folds
from .mobility import mobility_index

N_IONS = 12                     # per library entry (matches 12-ion DIA SIMD layout)
_MIN_LIBRARY_IONS = 4           # minimum in-range predicted ions required for every member of a target-decoy group
_CALIBRATION_SPECTRA = 1_000    # evenly spaced MS2 spectra sampled for initial mass calibration
_BLOCK = 65_536                 # rows per retention-time prediction block; limits temporary memory
_LOOK_ROWS = 600_000            # size limit of the second look, not a tuning knob: the best so many matches get one
MASS_COMB = 1.0005              # Da between neighbouring masses that peptides have (kCombSpacing in chemistry.hpp)


def no_matches() -> Any:
    return ext.MatchTable([], [], [], np.zeros((0, 2), dtype=np.int16), np.zeros((0, 2)))


def unmodified(sequences: list[str], charge: np.ndarray, spectrum: np.ndarray | None = None) -> Any:
    n = len(sequences)
    return ext.MatchTable((np.zeros(n, dtype=np.int32) if spectrum is None else spectrum).tolist(), sequences, charge.tolist(), np.full((n, 2), -1, dtype=np.int16), np.zeros((n, 2)))


def mixture_calibration(
    run: Any, db: Any, masses: Any, mod_masses: np.ndarray, hits: dict[str, Any], cal: MassCalibration, wide_precursor: float, wide_ppm: float, wide_da: float,
) -> MassCalibration:
    """Mass errors of the confident matches of a wide search, true errors separated from chance matches.

    Every b and y ion of a confident match picks the strongest peak inside the wide window; many of these peaks are there
    by chance. `fit_error_core` splits the errors into a normal core and a uniform background."""
    target, score = hits["decoy_rank"] == 0, hits["comb_score"]
    if cal.n_anchors < 15 or int((~target).sum()) < 10:
        return cal
    best = hits["rank"] == 0
    dec_scores = score[best & ~target]
    if dec_scores.size == 0:
        return cal
    anchor = best & target & (score >= np.percentile(dec_scores, 99.0))
    own = anchor & (hits["isotope_err"] == 0)
    if int(own.sum()) >= 20:
        shift, sigma, _ = fit_error_core(hits["pre_ppm"][own], wide_precursor)
        sig_use = max(0.5, sigma)
        tol_use = estimate_precursor_tolerance(hits, shift, sig_use, wide_precursor)
        cal = dataclasses.replace(cal, pre_shift_ppm=shift, pre_sigma_ppm=sig_use, pre_tol_ppm=tol_use)
    code = np.column_stack([hits["mod_type0"], hits["mod_type1"]])[anchor].astype(np.int64)
    pos = np.where(code > 0, np.column_stack([hits["mod_pos0"], hits["mod_pos1"]])[anchor].astype(np.int64), -1)
    anch_seqs = [hits["_hit_seq"][i] for i in np.flatnonzero(anchor).tolist()] if "_hit_seq" in hits else db.get_sequences(hits["seq_idx"][anchor].tolist())
    table = ext.MatchTable(hits["spec_idx"][anchor].tolist(), anch_seqs, hits["charge"][anchor].tolist(), pos.astype(np.int16), mod_masses[code])
    at, error = ext.fragment_mass_errors(run, table, masses, wide_ppm, wide_da)
    if wide_ppm > 0.0:
        shift, sigma, _ = fit_error_core(1e6 * error / at, wide_ppm)
        return dataclasses.replace(cal, frag_shift_ppm=shift, frag_sigma_ppm=max(1.0, sigma), frag_tol_ppm=float(np.clip(4.5 * sigma, 10.0, 45.0)))
    shift, sigma, _ = fit_error_core(error, wide_da)
    return dataclasses.replace(cal, frag_shift_da=shift, frag_sigma_da=max(0.08, sigma), frag_tol_da=float(np.clip(3.5 * sigma, 0.30, 0.65)))


def calibrate_direct(run: Any, database: Any, high_resolution: bool, spacing: float, fragment_spectra: np.ndarray, n_threads: int) -> MassCalibration:
    """Mass errors from a wide search of the isotope envelopes in evenly spaced fragment spectra."""
    db0 = database.open_shard(0)
    wide_precursor, wide_ppm, wide_da = 20.0, (40.0 if high_resolution else 0.0), (0.002 if high_resolution else 0.55)
    tol = ext.FragmentTolerance(wide_ppm, wide_da, 0.0, 0.0)
    spec, charge, mz = ext.unmix_spectra(run, no_matches(), database.residue_masses, tol, 0.0, wide_precursor, database.phospho, n_threads).queries()
    whole, of_spec = fragment_spectra, spec
    if run.has_mobility:                    # all slices of evenly spaced fragment spectra
        parent = np.asarray(run.metadata()["scan_num"])
        whole, of_spec = np.unique(parent[fragment_spectra]), parent[spec]
    pick = np.isin(of_spec, whole[np.unique(np.linspace(0, whole.size - 1, _CALIBRATION_SPECTRA).astype(np.int64))])
    queries = ext.Unmixed(run, spec[pick].tolist(), charge[pick].tolist(), mz[pick].tolist())
    settings = ext.SearchSettings(wide_precursor, 0.0, wide_ppm, wide_da, 0.0, 0.0, -1, 2, 2, 4, database.phospho)
    hits = database._on_every_part(
        lambda db: ext.full_search(run, db, settings, queries, ext.rough_search(run, db, settings, queries, n_threads), 0, len(queries), 1, n_threads)
    )
    cal = calibrate_dda_mass(hits, high_resolution, spacing, wide_precursor=wide_precursor)
    return mixture_calibration(run, db0, database.residue_masses, database.mod_masses, hits, cal, wide_precursor, wide_ppm, wide_da)


def elution_width(profile: np.ndarray) -> float:
    """Standard deviation, in spectra, of the mean elution peak in `profile` (peptides x neighbouring spectra)."""
    mean = np.median(profile, axis=0)
    mean = np.maximum(0.0, mean - np.min(mean))
    if not mean.max() > 0.0:
        return 1.0
    t, top = np.arange(mean.size), int(np.argmax(mean))
    half = 0.5 * mean[top]
    left = np.flatnonzero(mean[:top] < half)
    right = np.flatnonzero(mean[top:] < half)
    a = float(np.interp(half, [mean[left[-1]], mean[left[-1] + 1]], [t[left[-1]], t[left[-1] + 1]])) if left.size else 0.0
    b = float(np.interp(-half, [-mean[top + right[0] - 1], -mean[top + right[0]]], [t[top + right[0] - 1], t[top + right[0]]])) if right.size else float(mean.size - 1)
    return max(0.6, (b - a) / 2.3548)


def mod_signature(kind: np.ndarray) -> np.ndarray:
    """Order-independent 16-bit signature of up to two modification kinds per peptidoform (0 means unmodified)."""
    kind = mod_kind(kind)
    k0 = np.minimum(kind[:, 0], kind[:, 1]).astype(np.int64)
    k1 = np.maximum(kind[:, 0], kind[:, 1]).astype(np.int64)
    return (k0 << 8) | k1


def signature_strata(form: np.ndarray) -> np.ndarray:
    """Modification part of `peptidoform_strata` of `form_signatures`."""
    kind = np.column_stack([(form >> 8) & 0xFF, form & 0xFF]).astype(np.int64)
    return peptidoform_strata(np.zeros(form.size, dtype=np.uint8), kind)


def form_signatures(pair: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """Unique 64-bit key per (pair_id, modification composition)."""
    return (pair.astype(np.int64) << 16) | mod_signature(kind)


def _format_mod_seq(seq: str, pos_row: np.ndarray, kind_row: np.ndarray, mod_masses: np.ndarray) -> str:
    s = seq
    for p, k in sorted(((int(x), int(c)) for x, c in zip(pos_row, kind_row) if c > 0 and x >= 0), reverse=True):
        tag = "(UniMod:35)" if k == 1 else "(UniMod:21)" if k in (2, 3) else f"({float(mod_masses[k]):+.6f})"
        s = s[:p + 1] + tag + s[p + 1:]
    return s


def already_met(won: np.ndarray, form: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the direct search tells about each of the given `form_signatures`: at which charges (columns 0 to 4) it won envelopes,
    and whether its peptide won some in another form. `won` holds form << 3 | charge of every envelope that the target of a
    pair or one of its decoys won, so what is met says nothing about which of them is the target."""
    forms = np.unique(won >> 3)
    peptide = form >> 16
    n_forms = np.searchsorted(forms, (peptide + 1) << 16) - np.searchsorted(forms, peptide << 16)
    return np.isin((form[:, None] << 3) | np.arange(5), won), n_forms > np.isin(form, forms)


def complete_groups(db: Any, m: int, wanted: np.ndarray | None = None, n_threads: int = 1) -> list[np.ndarray]:
    """Peptidoforms of the database as groups x members: the target, then its decoys 1 to m; for modified forms then the
    decoys 1 to m with the displaced modification. One array per group size.

    A target and its decoys have the same residues, hence equally many forms for every modification composition; the
    k-th form of the target goes with the k-th form of every decoy. `wanted` restricts the groups to `form_signatures`."""
    rows = np.arange(db.n_peptidoforms(), dtype=np.int64) if wanted is None else db.places_of(np.unique(wanted), n_threads)
    if rows.size == 0:
        return []
    _, pair, rank, _, _, _, _, pos, kind = db.peptidoforms_at(rows)
    key, seat = form_signatures(pair, kind), rank + m * (kind > 63).any(axis=1)
    order = np.lexsort((pos[:, 1], pos[:, 0], seat, key))
    rows, key, seat = rows[order], key[order], seat[order]
    member = key * (2 * m + 1) + seat
    first = np.flatnonzero(np.concatenate(([True], member[1:] != member[:-1])))
    size = np.diff(np.concatenate((first, [rows.size])))
    block = np.flatnonzero(np.concatenate(([True], key[first[1:]] != key[first[:-1]])))
    n_members = np.diff(np.concatenate((block, [first.size])))
    needed = np.where((key[first[block]] & 0xFFFF) > 0, 2 * m + 1, m + 1)
    groups = []
    for width in (m + 1, 2 * m + 1):
        at = block[(n_members == width) & (needed == width)]
        sizes = size[at[:, None] + np.arange(width)]
        at = at[(sizes == sizes[:, :1]).all(axis=1)]
        if at.size:
            forms = size[at]
            of = np.repeat(np.arange(at.size), forms)
            k = np.arange(of.size) - np.repeat(np.concatenate(([0], np.cumsum(forms)))[:-1], forms)
            groups.append(rows[first[at[of][:, None] + np.arange(width)] + k[:, None]])
    return groups


def peptidoform_strata(semi: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """Pair-symmetric structural stratum `(semi << 24) | var_mod_bitmask` (`Phospho` 2 and `pAla` 3 share bit 1)."""
    s32 = semi.astype(np.int32)
    eff = np.where(kind == 3, 2, kind).astype(np.int32)
    b0 = np.where(eff[:, 0] > 0, np.left_shift(1, np.minimum(eff[:, 0] - 1, 22)), 0)
    b1 = np.where(eff[:, 1] > 0, np.left_shift(1, np.minimum(eff[:, 1] - 1, 22)), 0)
    return ((s32 << 24) | b0 | b1).astype(np.int32)


def look_again_at_modified(
    score: np.ndarray, is_target: np.ndarray, group: np.ndarray, family: np.ndarray, peptide: np.ndarray, minute: np.ndarray, rt_z: np.ndarray, charge: np.ndarray,
    length: np.ndarray, more: np.ndarray, n_threads: int,
) -> np.ndarray:
    """Scores of all forms after a second look at the modified ones, now beside the unmodified peptide.

    A modified form is rare without the unmodified peptide, elutes at its own time, and when it is false it often lives on
    fragments of the unmodified peptide and elutes with it. Trees learn from targets against decoys what the run itself
    shows of true forms: how far in time they are from the best match of the unmodified peptide, how good that match is,
    how these go with their own score, and with `more`: the precursor and the fragments that hold the modification.
    `peptide` names the peptide of a form within its `family`: 0 the target's, k that of decoy k. One set of trees starts from
    nothing and can overrule the scores, another starts from what the scores say and can only add to it, which is safer where
    a run has few modified forms; the mean of both, cross-fitted over families, puts the modified forms in a new order. The
    k-th form of this order takes the k-th best score that modified forms had, which keeps scores comparable between all forms."""
    rows = np.flatnonzero((group & 0xFFFFFF) != 0)
    rows = np.sort(rows[np.argsort(-score[rows], kind="stable")[:_LOOK_ROWS]])
    fold = assign_group_folds(family[rows])
    y = is_target[rows].astype(np.float32)
    if rows.size == 0 or any(min(y[fold != f].sum(), (1.0 - y[fold != f]).sum()) < 100 or not (fold == f).any() for f in range(3)):
        return score
    owner = np.unique(family, return_inverse=True)[1].astype(np.int64) * (int(peptide.max()) + 1) + peptide
    plain = np.flatnonzero((group & 0xFFFFFF) == 0)
    plain = plain[np.lexsort((minute[plain], -score[plain], owner[plain]))]
    plain = plain[np.concatenate(([True], owner[plain[1:]] != owner[plain[:-1]]))] if plain.size else plain
    at = np.minimum(np.searchsorted(owner[plain], owner[rows]), max(0, plain.size - 1))
    known = owner[plain[at]] == owner[rows] if plain.size else np.zeros(rows.size, dtype=bool)
    parent = np.where(known, plain[at], 0) if plain.size else np.zeros(rows.size, dtype=np.int64)
    x = np.column_stack([
        score[rows], np.where(known, minute[rows] - minute[parent], np.nan), np.where(known, score[parent], np.nan),
        rt_z[rows], np.where(known, charge[rows] - charge[parent], np.nan), charge[rows], length[rows], np.unique(group[rows], return_inverse=True)[1],
        more[rows],
    ]).astype(np.float32)
    none = np.zeros((rows.size, 1), dtype=np.float32)
    columns = np.arange(x.shape[1], dtype=np.int32)
    held = assign_group_folds(family[rows] ^ np.uint64(0x9E3779B97F4A7C15), 5) == 0
    new = np.zeros(rows.size, dtype=np.float64)
    shape = (0.05, 10.0, 5, 31, 40, 42, n_threads)
    for f in range(3):
        train, apply = np.flatnonzero(fold != f).astype(np.int32), np.flatnonzero(fold == f).astype(np.int32)
        fit, check = train[~held[train]], train[held[train]]
        starts = [None]
        curve = _decoy_share(score[rows[train]], is_target[rows[train]], 2 * int(peptide.max()))
        if curve is not None:
            least = 1.0 / train.size
            decoys = np.clip(np.interp(score[rows], *curve), least, 1.0 - least)
            starts.append(np.log((1.0 - decoys) / decoys))
        for start in starts:
            rounds = int(ext.fit_hgb_early_stop_indexed_cpp(x, none, fit, y[fit], check, y[check], columns, 50, 600, *shape, start=start))
            trees = ext.fit_hgb_indexed_cpp(x, none, train, y[train], columns, rounds, *shape, start=start)
            new[apply] += np.asarray(ext.score_hgb_trees_indexed(x, none, apply, *trees, n_threads)) + (0.0 if start is None else start[apply])
    out = score.copy()
    out[rows[np.lexsort((score[rows], new))]] = np.sort(score[rows])
    return out


def form_keys(pair: np.ndarray, rank: np.ndarray, pos: np.ndarray, kind: np.ndarray, charge: np.ndarray, size: int) -> np.ndarray:
    """One integer per (member of a pair, modifications, charge). `pos` and `kind` are rows x 2; kind 0: none."""
    z64 = charge.astype(np.int64)
    if z64.size and bool(np.any((z64 < 0) | (z64 >= 8))):
        raise ValueError("form_keys: charge must lie in [0, 7]")
    key = pair.astype(np.int64) * size + rank.astype(np.int64)
    if key.size and bool(np.any((key < 0) | (key >= (1 << 30)))):
        raise ValueError("form_keys: pair * size + rank exceeds 30-bit capacity")
    for k in (0, 1):
        used = kind[:, k] > 0
        key = (key << 15) | np.where(used, (pos[:, k].astype(np.int64) + 1) << 8 | kind[:, k].astype(np.int64), 0)
    return (key << 3) | z64


class DirectEvidence:
    """Envelopes that the peptide forms of library entries won in the direct search, sorted by form and time, and when those elute that it is sure of.

    `columns` gives three direct-search measures for candidate peaks of entries: best score won near the apex, log(1 + number won
    there), and best score won elsewhere, plus any pair-symmetric form indicators (`form_meta`). They speak for the form, at
    whatever charge it won, and not for the charge of the entry: decoys with a displaced precursor have the same."""

    TICKS = 10_000.0                # per minute
    _MAX_TICK = (1 << 26) - 1

    @staticmethod
    def forms_of(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The peptide forms of library entries, the first entry of every form, and the form of every entry; the same for all runs."""
        forms, first, form = np.unique(keys.astype(np.int64) >> 3, return_index=True, return_inverse=True)
        return forms, first, form.astype(np.int32)

    def __init__(
        self, entries: tuple[np.ndarray, np.ndarray, np.ndarray], won_key: np.ndarray, minute: np.ndarray, score: np.ndarray,
        found: pd.DataFrame | None = None, form_meta: np.ndarray | None = None,
    ) -> None:
        self.form_meta = form_meta
        self.nothing = float(score.min()) if score.size else 0.0
        forms, first, self.form = entries

        def place(key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            form = key.astype(np.int64) >> 3
            at = np.minimum(np.searchsorted(forms, form), max(0, forms.size - 1))
            return at, forms[at] == form if forms.size else np.zeros(form.size, dtype=bool)

        at, known = place(won_key)
        self.won = self._sorted(at[known], minute[known], score[known])
        # Entries of the forms that this search is sure of, and their minutes.
        self.sure, self.sure_minute = np.zeros(0, dtype=np.int64), np.zeros(0)
        if found is not None:
            at, known = place(found["key"].to_numpy())
            self.sure, self.sure_minute = first[at[known]], found["rt_min"].to_numpy(dtype=np.float64)[known]

    def _ticks(self, minute: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(np.nan_to_num(minute, nan=0.0).astype(np.float64) * self.TICKS).astype(np.int64), 0, self._MAX_TICK)

    def _sorted(self, owner: np.ndarray, minute: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        code = (owner.astype(np.int64) << 26) | self._ticks(minute)
        order = np.argsort(code, kind="stable")
        return code[order], score[order].astype(np.float32)

    def _near(self, form: np.ndarray, minute: np.ndarray, width: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        code, score = self.won
        base = form.astype(np.int64) << 26
        lo = np.searchsorted(code, base | self._ticks(minute - width), side="left")
        hi = np.searchsorted(code, base | self._ticks(minute + width), side="right")
        best = np.full(form.size, self.nothing, dtype=np.float32)
        rows = np.flatnonzero(hi > lo)
        if rows.size:
            n = (hi - lo)[rows]
            start = np.cumsum(n) - n
            best[rows] = np.maximum.reduceat(score[np.repeat(lo[rows] - start, n) + np.arange(int(n.sum()))], start)
        return best, lo, hi

    def pair_rank(self, pair: np.ndarray, n_pairs: int) -> np.ndarray:
        """Place of every pair in the order of the best envelope that its target or one of its decoys won."""
        code, score = self.won
        of_form, of_pair = np.full(int(self.form.max()) + 1 if self.form.size else 0, -np.inf), np.full(n_pairs, -np.inf)
        np.maximum.at(of_form, code >> 26, score)
        np.maximum.at(of_pair, pair, of_form[self.form])
        rank = np.empty(n_pairs, dtype=np.int64)
        rank[np.argsort(-of_pair, kind="stable")] = np.arange(n_pairs)
        return rank

    def columns(self, entry: np.ndarray, minute: np.ndarray, width: np.ndarray) -> np.ndarray:
        out = np.empty((entry.size, 3), dtype=np.float32)
        form, (code, score) = self.form[entry].astype(np.int64), self.won
        out[:, 0], lo, hi = self._near(form, minute, width)
        out[:, 1] = np.log1p(hi - lo)
        a, b = np.searchsorted(code, form << 26, side="left"), np.searchsorted(code, (form + 1) << 26, side="left")
        away = np.full(entry.size, self.nothing, dtype=np.float32)
        for left, right in ((a, lo), (hi, b)):
            rows = np.flatnonzero(right > left)
            if rows.size:
                n = (right - left)[rows]
                start = np.cumsum(n) - n
                away[rows] = np.maximum(away[rows], np.maximum.reduceat(score[np.repeat(left[rows] - start, n) + np.arange(int(n.sum()))], start))
        out[:, 2] = away
        if self.form_meta is not None:
            out = np.column_stack([out, self.form_meta[entry]])
        return out


def holds_modification(codes: np.ndarray, length: np.ndarray, pos: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """Which coded ions (rows x ions) of a peptide hold one of its modifications (`pos`, `kind`: rows x 2; kind 0: none)."""
    number, from_end = codes % 1000, codes >= 10_000
    out = np.zeros(codes.shape, dtype=bool)
    for k in range(pos.shape[1]):
        at = pos[:, k].astype(np.int64)[:, None]
        out |= (kind[:, k][:, None] > 0) & np.where(from_end, at >= length[:, None] - number, at < number)
    return out & (codes > 0)


def own_ion_columns(library: SpectralLibrary, entry: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """What candidate peaks show of the fragments that set a modified form apart from the unmodified peptide.

    Columns: agreement of these fragments with the library, their amount per library share against that of the shared
    fragments (0: none, 1/2: equal), how many are there, and the library share of those. Every fragment of an unmodified
    form is its own."""
    out = np.empty((entry.size, 4), dtype=np.float32)
    slot = np.arange(N_IONS)
    for a in range(0, entry.size, 1 << 20):
        e = entry[a:a + (1 << 20)].astype(np.int64)
        first = library.frag_offsets[e]
        there = slot < (library.frag_offsets[e + 1] - first)[:, None]
        at = np.where(there, first[:, None] + slot, 0)
        share = np.where(there, library.frag_int[at], 0.0).astype(np.float64)
        area = np.where(there, np.maximum(0.0, areas[a:a + (1 << 20)]), 0.0).astype(np.float64)
        own = there & library.frag_own[at]
        own |= there & ~own.any(axis=1, keepdims=True)
        s, x = np.where(own, share, 0.0), np.where(own, area, 0.0)
        s_own, x_own = s.sum(axis=1), x.sum(axis=1)
        s_rest, x_rest = share.sum(axis=1) - s_own, area.sum(axis=1) - x_own
        level, rest = x_own / np.maximum(1e-30, s_own), np.where(s_rest > 1e-12, x_rest / np.maximum(1e-30, s_rest), 0.0)
        o = out[a:a + (1 << 20)]
        o[:, 0] = np.sqrt(s * x).sum(axis=1) / np.sqrt(np.maximum(1e-30, s_own * x_own))
        o[:, 1] = np.where(s_rest > 1e-12, level / np.maximum(1e-30, level + rest), 0.5)
        o[:, 2] = (x > 0.0).sum(axis=1)
        o[:, 3] = np.where(x > 0.0, s, 0.0).sum(axis=1) / np.maximum(1e-30, s_own)
    return out


def other_windows(mz: np.ndarray, charge: np.ndarray, windows: np.ndarray, m: int) -> np.ndarray:
    """m places (rows x m) for a precursor that is not there: in the isolation windows nearest to its own that hold neither the
    precursor nor the same peptide at another charge, equally far into the window and whole teeth of the comb of peptide masses
    away. Where a run has too few windows for that, the last places are the nearest inside a window that are 5 or more teeth away."""
    lo, hi = windows[np.argsort(windows[:, 0], kind="stable")].T
    reach = np.maximum.accumulate(hi)

    def apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:         # no window holds both
        left, right = np.minimum(a, b), np.maximum(a, b)
        return reach[np.maximum(0, np.searchsorted(lo, left, side="right") - 1)] <= right

    own = np.maximum(0, np.searchsorted(lo, mz, side="right") - 1)
    depth = np.clip((mz - lo[own]) / (hi[own] - lo[own]), 0.0, 1.0)
    mass = (mz - MASS_PROTON) * charge
    out = mz[:, None] + MASS_COMB * np.resize([5.0, -5.0, -6.0], m) / charge[:, None]
    found = np.zeros(mz.size, dtype=np.int64)

    def take(rows: np.ndarray, at: np.ndarray, free: np.ndarray) -> None:
        out[rows[free], found[rows[free]]] = at[free]
        found[rows[free]] += 1

    for step in range(2, 2 * lo.size + 2):
        w = own + (step // 2 if step % 2 else -(step // 2))
        rows = np.flatnonzero((found < m) & (w >= 0) & (w < lo.size))
        t, z, w = mz[rows], charge[rows], w[rows]
        at = t + np.rint((lo[w] + depth[rows] * (hi[w] - lo[w]) - t) * z / MASS_COMB) * MASS_COMB / z
        free = apart(t, at) & (at >= lo[0]) & (at < reach[-1])
        for other in range(1, 5):
            free &= (z == other) | apart(mass[rows] / other + MASS_PROTON, at)
        take(rows, at, free)
    teeth = 5
    while (rows := np.flatnonzero(found < m)).size and teeth * MASS_COMB < (reach[-1] - lo[0]) * charge[rows].max():
        for side in (teeth, -teeth):
            rows = np.flatnonzero(found < m)
            at = mz[rows] + MASS_COMB * side / charge[rows]
            take(rows, at, (at >= lo[0]) & ~apart(at, at))
        teeth += 1
    return out


def predicted_library(
    db: Any, m: int, groups: np.ndarray, charge_allowed: np.ndarray, models: Any, masses: Any, mod_masses: np.ndarray, retention: OofRtModel, precursor_range: tuple[float, float],
    fragment_range: tuple[float, float], n_threads: int, pairs: np.ndarray, phos_codes: Any = (2, 3), windows: np.ndarray | None = None, mobility: OofRtModel | None = None,
) -> SpectralLibrary:
    """The given groups of peptidoforms (`complete_groups`) as the run would show them. `charge_allowed[i, z]`: group i enters
    with charge z, if that precursor lies inside the isolation windows. `pairs`: number of every pair in the whole database.

    `windows` (isolation windows, rows of lower and upper end) is given for forms that are known from another charge: such a form
    may well be there and yet not at this charge. Every group then has m more decoys, the target itself with its precursor in
    `other_windows`."""
    if windows is not None:
        groups = np.column_stack([groups, np.repeat(groups[:, :1], m, axis=1)])
    size = groups.shape[1]
    seq_idx, pair, rank, peptide, mass, missed, semi, pos, kind = db.peptidoforms_at(groups.ravel())
    groups = np.arange(groups.size).reshape(groups.shape)           # from here on, places in these arrays
    charges = np.arange(charge_allowed.shape[1])
    target_mz = (mass[groups[:, 0]][:, None] + charges * MASS_PROTON) / np.maximum(1, charges)
    row, z = np.nonzero(charge_allowed & (target_mz >= precursor_range[0]) & (target_mz <= precursor_range[1]))
    charge, member = z.astype(np.int32), groups[row]
    mz = (mass[member] + charge[:, None] * MASS_PROTON) / charge[:, None]
    if windows is not None:
        mz[:, -m:] = other_windows(mz[:, 0], charge, windows, m)

    def forms(rows: np.ndarray, sequences: list[str], z_: np.ndarray, displaced: bool = False) -> Any:
        code = kind[rows].astype(np.int64)
        return ext.MatchTable(
            np.zeros(rows.size, dtype=np.int32), sequences, np.ascontiguousarray(z_, dtype=np.int32),
            pos[rows].astype(np.int16), mod_masses[code if displaced else mod_kind(code)],
        )

    target = member[:, 0]
    family = sequence_cv_group_ids(db.get_target_peps_il(peptide[target].tolist()))
    entry = member.ravel()
    all_seq = db.get_sequences(seq_idx[entry].tolist())
    all_charge = np.repeat(charge, size)
    folds_m = model_folds(family)
    _can_dedup = (
        size > m + 1 and entry.size > 0
        and np.array_equal(seq_idx[member[:, m + 1 :]], np.broadcast_to(seq_idx[member[:, :1]], (member.shape[0], size - m - 1)))
        and np.array_equal(pos[member[:, m + 1 :]], np.broadcast_to(pos[member[:, :1]], (member.shape[0], size - m - 1, pos.shape[1])))
        and np.array_equal(mod_kind(kind[member[:, m + 1 :]]), np.broadcast_to(mod_kind(kind[member[:, :1]]), (member.shape[0], size - m - 1, kind.shape[1])))
    )
    if _can_dedup:
        # Column 0 is target, columns `1..m` are sequence decoys, and all columns `m+1..size-1` (displaced-PTM decoys
        # under `mod_kind` and/or window-copy decoys) have identical `(sequence, charge, mod_pos, mod_kind)` to column 0.
        core_w = m + 1
        extra_w = size - core_w
        core_member = member[:, :core_w].ravel()
        core_seq = db.get_sequences(seq_idx[core_member].tolist())
        core_charge = np.repeat(charge, core_w)
        c_share, c_codes = models.predict_strongest(forms(core_member, core_seq, core_charge), np.repeat(folds_m, core_w), *fragment_range, N_IONS, n_threads)
        n_g = member.shape[0]
        c_share = c_share.reshape(n_g, core_w, N_IONS)
        c_codes = c_codes.reshape(n_g, core_w, N_IONS)
        share = np.concatenate([c_share, np.repeat(c_share[:, :1, :], extra_w, axis=1)], axis=1).reshape(-1, N_IONS)
        codes = np.concatenate([c_codes, np.repeat(c_codes[:, :1, :], extra_w, axis=1)], axis=1).reshape(-1, N_IONS)
    else:
        share, codes = models.predict_strongest(forms(entry, all_seq, all_charge), np.repeat(folds_m, size), *fragment_range, N_IONS, n_threads)
    seen = codes > 0
    enough = (seen.sum(axis=1).reshape(-1, size) >= _MIN_LIBRARY_IONS).all(axis=1)
    if not enough.all():
        of_entry = np.repeat(enough, size)
        entry, all_charge, share, codes, seen = entry[of_entry], all_charge[of_entry], share[of_entry], codes[of_entry], seen[of_entry]
        all_seq = [s for s, k in zip(all_seq, of_entry.tolist()) if k]
        mz, target, family = mz[enough], target[enough], family[enough]
    n = target.size
    shares = share / np.maximum(1e-30, share.max(axis=1, keepdims=True)) if entry.size else share
    own = holds_modification(codes, np.fromiter(map(len, all_seq), dtype=np.int64, count=len(all_seq)), pos[entry], kind[entry])
    # A decoy with a displaced modification has the ions, shares and time predicted for its target, at its own masses.
    ion_mz = ext.ions_of_codes(forms(entry, all_seq, all_charge, displaced=True), masses, codes, n_threads)

    folds_e = np.repeat(assign_group_folds(family), size)
    times = np.zeros(entry.size, dtype=np.float64)
    mobilities = None if mobility is None else np.full(entry.size, np.nan)
    _mk_e = mod_kind(kind[entry])
    ox_e = (_mk_e == 1).sum(axis=1).astype(np.int32)
    ph_e = np.isin(_mk_e, phos_codes).sum(axis=1).astype(np.int32)
    _n_ex_need = max(retention.n_extra_mods, 0 if mobility is None else mobility.n_extra_mods)
    if _n_ex_need > 0:
        _mp_e = pos[entry]
        _ex_codes_e = [k for k in range(4, min(64, len(mod_masses))) if float(mod_masses[k]) != 0.0 and k not in phos_codes]
        _ex_cols_e: list[np.ndarray] = []
        for _kc in _ex_codes_e:
            _ex_cols_e.append(((_mk_e == _kc) & (_mp_e == 0)).sum(axis=1).astype(np.float64))
            _ex_cols_e.append(((_mk_e == _kc) & (_mp_e > 0)).sum(axis=1).astype(np.float64))
        extra_e = np.column_stack(_ex_cols_e) if _ex_cols_e else None
    else:
        extra_e = None
    sidx_e = seq_idx[entry]
    for a in range(0, entry.size, _BLOCK):
        part = slice(a, min(a + _BLOCK, entry.size))
        u_si, inv_si = np.unique(sidx_e[part], return_inverse=True)
        u_seqs = db.get_sequences(u_si.tolist())
        u_irts = np.asarray(ext.analytical_irts(u_seqs))
        idx_part = u_irts[inv_si]
        ex_part = None if extra_e is None else extra_e[part]
        times[part] = retention.predict(
            ext.featurize_peptides_rt(u_seqs, n_threads), ext.terminal_hydrophobicity(u_seqs), inv_si, idx_part,
            ox_e[part], ph_e[part], all_charge[part], folds_e[part], n_threads, sequences=u_seqs, extra_mods=ex_part,
        ) if retention.valid else idx_part
        if mobility is not None and mobilities is not None:
            mobilities[part] = 1e-3 * mobility.predict(
                ext.featurize_peptides_rt(u_seqs, n_threads), ext.terminal_hydrophobicity(u_seqs), inv_si, mobility_index(mass[entry[part]], all_charge[part]),
                ox_e[part], ph_e[part], all_charge[part], folds_e[part], n_threads, sequences=u_seqs, extra_mods=ex_part,
            )

    offset, protein = db.pep_prot_csr()
    protein_names = db.protein_names
    label = {p: ";".join(protein_names[x] for x in protein[offset[p]:offset[p + 1]].tolist()) for p in np.unique(peptide[target]).tolist()}
    ranks = np.tile(np.concatenate(([0], np.tile(np.arange(1, m + 1), (size - 1) // m))).astype(np.int32), n)
    named = list(all_seq)
    for i in np.flatnonzero((kind[entry] > 0).any(axis=1)).tolist():
        named[i] = _format_mod_seq(all_seq[i], pos[entry[i]], kind[entry[i]], mod_masses)
    t_strat = peptidoform_strata(semi[target], kind[target])
    library = SpectralLibrary(
        n_prec=entry.size, n_decoys_per_target=m, precursor_mz=mz.ravel(), charge=all_charge, irt=times,
        pair_id=np.repeat(np.arange(n, dtype=np.int32), size), decoy_rank=ranks, pep_seq=all_seq,
        mod_seq=[s if k == 0 else f"DECOY_{k}_{s}" for s, k in zip(named, ranks.tolist())],
        proteins=[label[p] if k == 0 else f"DECOY_{k}|{label[p]}" for p, k in zip(np.repeat(peptide[target], size).tolist(), ranks.tolist())],
        frag_offsets=np.concatenate(([0], np.cumsum(seen.sum(axis=1)))).astype(np.int64), frag_mz=ion_mz[seen].astype(np.float64), frag_int=shares[seen].astype(np.float32),
        stratum=np.repeat(t_strat, size), frag_code=codes[seen].astype(np.int32), displaced=(kind[entry] > 63).any(axis=1) | np.tile(np.arange(size) >= size - (0 if windows is None else m), n), frag_own=own[seen], mobility=mobilities, mobility_sigma=None if mobility is None else 1e-3 * mobility.sigma,
    )
    whole = pairs[pair[entry]].astype(np.int64)
    meta = np.column_stack([missed[target], (kind[target] > 0).sum(axis=1), semi[target], np.full(n, windows is not None)]).astype(np.float32)
    library.forms = (form_keys(whole, rank[entry], pos[entry], kind[entry], all_charge, m + 1), np.repeat(meta, size, axis=0))
    return library


def join_libraries(parts: list[SpectralLibrary], n_decoys: int, won: dict[Any, tuple[np.ndarray, ...]] | None = None) -> SpectralLibrary:
    """Concatenate per-shard SpectralLibrary chunks into one unified library."""
    parts = [p for p in parts if p.n_prec > 0]
    if not parts:
        return SpectralLibrary(0, n_decoys, np.zeros(0), np.zeros(0, np.int32), np.zeros(0), np.zeros(0, np.int32),
                               np.zeros(0, np.int32), [], [], [], np.zeros(1, np.int64), np.zeros(0), np.zeros(0, np.float32))
    pair_ids, foffs = [], [np.zeros(1, dtype=np.int64)]
    pair_base, frag_base = 0, 0
    for p in parts:
        pair_ids.append(p.pair_id + np.int32(pair_base))
        pair_base += int(p.pair_id.max()) + 1
        foffs.append(p.frag_offsets[1:] + frag_base)
        frag_base += int(p.frag_offsets[-1])
    lib = SpectralLibrary(
        n_prec=sum(p.n_prec for p in parts),
        n_decoys_per_target=n_decoys,
        precursor_mz=np.concatenate([p.precursor_mz for p in parts]),
        charge=np.concatenate([p.charge for p in parts]),
        irt=np.concatenate([p.irt for p in parts]),
        pair_id=np.concatenate(pair_ids),
        decoy_rank=np.concatenate([p.decoy_rank for p in parts]),
        pep_seq=[s for p in parts for s in p.pep_seq],
        mod_seq=[s for p in parts for s in p.mod_seq],
        proteins=[s for p in parts for s in p.proteins],
        frag_offsets=np.concatenate(foffs),
        frag_mz=np.concatenate([p.frag_mz for p in parts]),
        frag_int=np.concatenate([p.frag_int for p in parts]),
        stratum=np.concatenate([p.stratum for p in parts]) if all(p.stratum is not None for p in parts) else None,
        frag_code=np.concatenate([p.frag_code for p in parts]) if all(p.frag_code is not None for p in parts) else None,
        displaced=np.concatenate([p.displaced for p in parts]) if all(p.displaced is not None for p in parts) else None,
        frag_own=np.concatenate([p.frag_own for p in parts]) if all(p.frag_own is not None for p in parts) else None,
        mobility=np.concatenate([p.mobility for p in parts]) if all(p.mobility is not None for p in parts) else None, mobility_sigma=parts[0].mobility_sigma,
    )
    if won is not None:
        keys, meta = (np.concatenate([p.forms[j] for p in parts]) for j in (0, 1))
        entries = DirectEvidence.forms_of(keys)
        lib.direct = {run: DirectEvidence(entries, *won.pop(run), meta) for run in list(won)}
    return lib

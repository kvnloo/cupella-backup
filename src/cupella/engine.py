"""Unified zero-tuning proteomics engine (DDA, DIA, PTM localization, MaxLFQ quant)."""

from __future__ import annotations
import gc
import math
import re

import hashlib
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression

from . import _cupella_ext as ext
from .calibration import (
    MassCalibration,
    calibrate_dda_mass,
    detect_acquisition_mode,
    detect_ms2_resolution,
    MonotoneRTModel,
    OofRtModel,
    fit_monotone_rt,
    fit_rt_model,
    robust_mad,
)
from .fdr import (
    _decoy_share,
    _enough_to_calibrate,
    PROTEIN_COLUMNS,
    assign_group_folds,
    collapse_and_fdr,
    marginal_subgroup_mk_qvalues,
    stratified_collapse_and_fdr,
    stratified_mk_qvalues,
    subgroup_calibrated_collapse_and_fdr,
    group_cv_rescore,
    infer_protein_groups,
    match_error,
    multi_knockoff_qvalues,
    sequence_cv_group_ids,
    spectrum_level_mk_qvalues as _spectrum_level_mk_qvalues,
)
from . import relatives
from .evidence import Judge, learn_promise, least_worth, look_of
from .prior import MatchOdds, SearchSpace
from .runs import Look, Minutes, OtherRuns, look_again
from .survey import Precursors, Survey, groups_seen, look_for_missing
from .mixture import (
    AGREEMENT_COLUMNS,
    confident_matches,
    drop_repeats,
    evidence_matrix,
    fit_models,
    fit_spectrum_models,
    match_table,
    mod_kind,
    model_folds,
)
from .library import SpectralLibrary, build_insilico_library, load_tsv_library, read_fasta, write_tsv_library
from .isobaric import neighbour_matrices, quantify_labels, read_impurities, read_signals
from .mobility import Cells, MobilityModel, at_home, mobility_index, one_list_per_entry, sliced, whole_pairs
from .tims import is_tims, read_tims
from .own_library import already_met, calibrate_direct, complete_groups, elution_width, form_keys, form_signatures, join_libraries, look_again_at_modified, mixture_calibration, no_matches, own_ion_columns, peptidoform_strata, predicted_library, signature_strata
from .ptm import (
    PHOSPHATE,
    elution_groups,
    finalize_phospho_localization,
    has_phospho_mod,
    learn_sites,
    parse_mod_seq_phospho,
    peptide_forms,
    place_phosphates,
    sulfate_share,
)
from .quant import (
    build_anndata,
    delayed_normalize_runs,
    interference_weighted_precursor_quant,
    maxlfq_rollup,
)

# Fixed dimensionless knockoff multiplicity m=3 (1 target vs 3 paired decoys; see METHOD.md constant audit)
_N_DECOYS_PER_TARGET = 3
_MASS_PROTON = 1.007276466621
_QUERY_BLOCK = 65_536
# Evidence of the rescoring model that is not reported
_WORKING_COLUMNS = ("unclaimed_share", *AGREEMENT_COLUMNS[1:])


@dataclass
class CupellaResult:
    mode: str
    psms: pd.DataFrame
    peptides: pd.DataFrame
    proteins: pd.DataFrame
    ptm_sites: pd.DataFrame
    protein_matrix: pd.DataFrame
    precursor_counts: pd.DataFrame
    run_metadata: pd.DataFrame
    diagnostics: dict[str, Any] = field(default_factory=dict)
    own_library: SpectralLibrary | None = field(default=None, repr=False)
    protein_errors: pd.DataFrame | None = None      # standard errors of `protein_matrix` (isobaric labels)
    precursors: pd.DataFrame | None = None          # of data-dependent runs: every precursor in every run in which it was identified or, known from others, found

    def export_own_library(self, tsv_path: str | Path) -> Path:
        """Export the self-trained library-free DIA SpectralLibrary to a reusable TSV file."""
        if self.own_library is None:
            raise ValueError("No self-trained DIA library is attached to this CupellaResult")
        return write_tsv_library(self.own_library, tsv_path)

    def to_anndata(self) -> Any:
        if self.proteins.empty or "is_target" not in self.proteins.columns:
            prot_var = pd.DataFrame(index=pd.Index([], name="protein_group"))
        else:
            prot_var = self.proteins[self.proteins["is_target"]].drop_duplicates("protein_group").set_index("protein_group")
        adata = build_anndata(self.protein_matrix, self.precursor_counts, prot_var, self.run_metadata)
        if self.protein_errors is not None:
            adata.layers["log2_error"] = self.protein_errors.T.to_numpy(dtype=np.float32)
        return adata

    def write(
        self,
        output_dir: str | Path,
        write_h5ad: bool = False,
        *,
        max_q: float | None = None,
        write_all: bool = False,
    ) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if write_all or (max_q is not None and float(max_q) >= 1.0):
            eff_max_q = 1.0
            psms_out = self.psms
            peps_out = self.peptides
        else:
            fdr_tgt = float(self.diagnostics.get("fdr_target", 0.01))
            eff_max_q = float(max_q) if max_q is not None else max(fdr_tgt, 0.05)
            q_col = "precursor_q" if (self.mode == "dia" and "precursor_q" in self.psms.columns) else "spectrum_q"
            if not self.psms.empty and q_col in self.psms.columns:
                qv = pd.to_numeric(self.psms[q_col], errors="coerce")
                keep_m = qv <= eff_max_q
                if self.mode == "dia" and "run_precursor_q" in self.psms.columns:
                    rqv = pd.to_numeric(self.psms["run_precursor_q"], errors="coerce")
                    keep_m = keep_m | (rqv <= eff_max_q)
                psms_out = self.psms[keep_m]
            else:
                psms_out = self.psms
            if not self.peptides.empty and "peptide_q" in self.peptides.columns:
                pqv = pd.to_numeric(self.peptides["peptide_q"], errors="coerce")
                peps_out = self.peptides[pqv <= eff_max_q]
            else:
                peps_out = self.peptides
        self.diagnostics["output_max_q"] = float(eff_max_q)
        self.diagnostics["n_psms_total"] = int(len(self.psms))
        self.diagnostics["n_psms_written"] = int(len(psms_out))
        self.diagnostics["n_peptides_total"] = int(len(self.peptides))
        self.diagnostics["n_peptides_written"] = int(len(peps_out))
        for name, df in (
            ("psms.tsv", psms_out),
            ("peptides.tsv", peps_out),
            ("proteins.tsv", self.proteins),
            ("ptm_sites.tsv", self.ptm_sites),
            ("protein_matrix.tsv", self.protein_matrix.reset_index()),
            *([] if self.protein_errors is None else [("protein_errors.tsv", self.protein_errors.reset_index())]),
            *([] if self.precursors is None else [("precursors.tsv", self.precursors)]),
            ("run_metadata.tsv", self.run_metadata.reset_index()),
        ):
            _atomic_write_tsv(out / name, df)
        if write_h5ad:
            _atomic_write_h5ad(out / "protein_matrix.h5ad", self.to_anndata())


def _atomic_write_h5ad(path: Path, adata: Any) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        adata.write_h5ad(tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _single_print_boundary() -> float:
    """Read the float32 scientific-notation switch from the installed NumPy.

    Legacy printers can change the digits too. In those modes let NumPy
    render each page exactly as it would render the complete column.
    """
    if not ext.tsv_single or np.get_printoptions().get("legacy"):
        return 0.
    single = np.finfo(np.float32)
    edge = np.array([1.e-4, 1.e-3], dtype=np.float32).astype(str)
    if edge.tolist() != ["1e-04", "0.001"]:
        return 0.
    powers = 10. ** np.arange(int(np.log10(float(single.max))) + 1)
    printed = powers.astype(np.float32).astype(str)
    return next((float(x) for x, text in zip(powers, printed) if "e" in text), 0.)


def _tsv_columns(df: pd.DataFrame, *, single: bool = False) -> list[Any] | None:
    """Columns of `df` as the compiled writer takes them, or None if a column needs the general writer."""
    out: list[Any] = []
    for _, c in df.items():
        if isinstance(c.dtype, np.dtype) and (c.dtype.kind in "iub" or c.dtype == np.float64 or (single and c.dtype == np.float32)):
            out.append(c.to_numpy())
        elif isinstance(c.dtype, np.dtype) and c.dtype.kind == "f":
            v = c.to_numpy()
            out.append(np.where(np.isnan(v), "", v.astype(str)).tolist())
        elif pd.api.types.is_string_dtype(c.dtype) or c.dtype == object:
            v = c.tolist()
            if not all(type(x) is str for x in v):
                return None
            out.append(v)
        else:
            return None
    return out


def _atomic_write_tsv(path: Path, df: pd.DataFrame, n_threads: int = 0) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            names = [str(c) for c in df.columns]
            page = ext.tsv_page_rows(n_threads)
            upper = _single_print_boundary() if any(isinstance(t, np.dtype) and t == np.float32 for t in df.dtypes) else 0.
            # Limit both the Python conversions and the native scratch to
            # one page. No header or raw pointer is retained between pages.
            formatted = len(df) > 0
            for first in range(0, len(df), page):
                block = df if len(df) <= page else df.iloc[first:first + page]
                columns = _tsv_columns(block, single=bool(upper))
                if columns is None or not ext.write_tsv(f.fileno(), names, columns, len(block), n_threads, first == 0, upper):
                    formatted = False
                    break
                del columns
            if not formatted:
                # A late page can need CSV quoting. Restart on the same
                # private file; never publish a prefix of a mixed format.
                f.seek(0)
                f.truncate()
                df.to_csv(f, sep="\t", index=False, lineterminator="\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load_run(path: Path, n_threads: int) -> Any:
    ext.give_back_memory()          # what the run before has used
    if is_tims(path):
        return read_tims(ext, path, n_threads)
    if not path.is_file():
        raise FileNotFoundError(f"Spectra file not found: {path}")
    low = path.name.lower()
    if low.endswith(".mzml"):
        return ext.read_mzml(str(path), n_threads)
    if low.endswith(".mgf"):
        return ext.read_mgf(str(path))
    raise ValueError(f"Unsupported spectra format (expected .mzML, .mgf or a timsTOF .d folder): {path.name}")


def _run_content_fingerprint(run: Any, meta: dict[str, Any]) -> tuple[tuple[Any, ...], int]:
    """Compute a deterministic, filename-independent fingerprint of a loaded MS run."""
    n_spec = int(run.n_spectra)
    n_peaks = int(meta["n_peaks"])
    ms_level = np.asarray(meta["ms_level"])
    n_ms1 = int((ms_level == 1).sum())
    ms2_idx = np.flatnonzero(ms_level == 2)
    n_ms2 = int(ms2_idx.size)
    rts = np.asarray(meta["rt_min"], dtype=np.float64)
    pmz = np.asarray(meta["precursor_mz"], dtype=np.float64)
    isol = np.asarray(meta["iso_lower"], dtype=np.float64)
    sum_rt = round(float(np.sum(rts[np.isfinite(rts)])), 6)
    sum_pmz = round(float(np.sum(pmz[np.isfinite(pmz)])), 6)
    sum_isol = round(float(np.sum(isol[np.isfinite(isol)])), 6)
    sample_stats: list[tuple[int, float, float]] = []
    if ms2_idx.size > 0:
        picks = [int(ms2_idx[0])]
        if ms2_idx.size > 2:
            picks.append(int(ms2_idx[ms2_idx.size // 2]))
        if ms2_idx.size > 1:
            picks.append(int(ms2_idx[-1]))
        for si in picks:
            smz, sint = run.spectrum_peaks(si)
            sample_stats.append((
                int(smz.size),
                round(float(np.sum(smz, dtype=np.float64)), 6),
                round(float(np.sum(sint, dtype=np.float64)), 6),
            ))
    elif n_spec > 0:
        smz, sint = run.spectrum_peaks(0)
        sample_stats.append((
            int(smz.size),
            round(float(np.sum(smz, dtype=np.float64)), 6),
            round(float(np.sum(sint, dtype=np.float64)), 6),
        ))
    fp: tuple[Any, ...] = (n_spec, n_peaks, n_ms1, n_ms2, sum_rt, sum_pmz, sum_isol, tuple(sample_stats))
    h64 = int.from_bytes(hashlib.blake2b(repr(fp).encode("utf-8"), digest_size=8).digest(), "little")
    return fp, h64


def _dia_isomer_groups(library: SpectralLibrary) -> np.ndarray:
    """Lexicographic rank of the target's (sequence, charge, rounded mass) for each library row."""
    n = library.n_prec
    if not n:
        return np.empty(0, dtype=np.int32)
    # A pair is represented by its last target. With a targetless pair each row retains
    # its own key. Factorize the keys only for representatives, not all their decoys.
    pair, labels = pd.factorize(library.pair_id)
    target = np.full(labels.size, -1, dtype=np.int64)
    t = np.flatnonzero(library.decoy_rank == 0)
    np.maximum.at(target, pair[t], t)
    rep = target[pair]
    del pair, target, labels, t
    missing = np.flatnonzero(rep < 0)
    rep[missing] = missing
    use = np.flatnonzero(rep == np.arange(n))
    letters = np.asarray(library.pep_seq, dtype=object)[use]
    seq = pd.factorize(letters, sort=True)[0]
    charge = library.charge[use]
    mz = np.rint(np.asarray(library.precursor_mz[use], dtype=np.float64) * 100.0)
    if not np.all(np.isfinite(mz)):
        raise ValueError("nonfinite isomer mass")
    order = np.lexsort((mz, charge, seq))
    left, right = order[:-1], order[1:]
    change = (seq[right] != seq[left]) | (charge[right] != charge[left]) | (mz[right] != mz[left])
    out = np.empty(n, dtype=np.int32)
    out[use[order]] = np.cumsum(np.r_[False, change], dtype=np.int32)
    return out[rep]


def _compete_dia_fragments(
    scores: np.ndarray,
    prec_idx: np.ndarray,
    pair_id: np.ndarray,
    decoy_rank: np.ndarray,
    run_idx: np.ndarray,
    rt_apex: np.ndarray,
    frag_areas: np.ndarray,
    library: SpectralLibrary,
    run_ms2_tol_ppm: list[float],
    run_rt_tol_min: list[float],
    run_strip_lo: list[np.ndarray],
    n_threads: int = 1,
    strip: np.ndarray | None = None,
    mobility: np.ndarray | None = None,
    run_mobility_tol: list[float] | None = None,
) -> np.ndarray:
    """Strictly T/D-blind greedy fragment-level peak competition per (run, isolation strip).

    Visits candidate peaks descending by score (down to median + 1.5 * MAD) inside each
    independent (run, strip) bucket and claims each unclaimed observed fragment
    (m/z +/- ms2_tol_ppm, RT +/- rt_tol_min) for surviving peaks from distinct pair_ids.
    Each peak's excess score above the null median scales continuously by
    1 - (1 - u)^2 = u * (2 - u), where u in [0, 1] is the unclaimed share of its
    library spectral-cosine inner product sum_k sqrt(area_k * p_lib,k), eliminating
    the discrete min_unclaimed cutoff.
    """
    n = scores.size
    if n < 2:
        return scores
    # Estimate null location & scale strictly from decoy winners (falling back to all winners only if no decoys exist)
    # so narrow-window enriched libraries where most winners are real peptides never disable fragment competition.
    dec_sc = scores[decoy_rank > 0]
    ref_sc = dec_sc if dec_sc.size > 0 else scores
    med = float(np.median(ref_sc))
    mad = max(1e-3, 1.4826 * float(np.median(np.abs(ref_sc - med))))
    sc_cut = med + 1.5 * mad if ref_sc.size >= 50 else -np.inf
    if not np.any(scores >= sc_cut):
        return scores
    floor_sc = float(np.min(scores))
    max_sc = float(np.max(scores))
    strip_of = np.full(n, -1, dtype=np.int32)
    pmz_lib = library.precursor_mz
    for ri, s_lo in enumerate(run_strip_lo):
        if s_lo.size == 0:
            continue
        mr = (run_idx == ri) if len(run_strip_lo) > 1 else slice(None)
        p_sub = prec_idx[mr]
        if p_sub.size > 0:
            strip_of[mr] = (np.searchsorted(s_lo, pmz_lib[p_sub], side="right") - 1).astype(np.int32)
    if strip is not None:
        strip_of = np.where(strip >= 0, strip, strip_of).astype(np.int32)
    # Infer whether bare 'C' in library.mod_seq carries implicit fixed Carbamidomethyl (+57.0215 Da) directly
    # from the first unmodified C-containing entry's precursor m/z (zero hardcoded library assumptions).
    _default_carbam_c = False
    _aa_m = {
        "G": 57.021463735, "A": 71.037113805, "S": 87.032028435, "P": 97.052763875,
        "V": 99.068413945, "T": 101.047678505, "C": 103.009184505, "I": 113.084064015,
        "L": 113.084064015, "N": 114.042927470, "D": 115.026943065, "Q": 128.058577540,
        "K": 128.094963050, "E": 129.042593135, "M": 131.040484645, "H": 137.058911875,
        "F": 147.068413945, "R": 156.101111050, "Y": 163.063328575, "W": 186.079312980,
    }
    for _li, _ms in enumerate(library.mod_seq):
        if "C" in _ms and "(" not in _ms and "[" not in _ms and not _ms.startswith("DECOY_"):
            if all(ch in _aa_m for ch in _ms):
                _z = int(library.charge[_li])
                if _z >= 1:
                    _bare_mz = (sum(_aa_m[ch] for ch in _ms) + 18.010564684 + _z * 1.007276466621) / _z
                    _cb_mz = _bare_mz + (_ms.count("C") * 57.021463735) / _z
                    _obs_mz = float(pmz_lib[_li])
                    _default_carbam_c = abs(_obs_mz - _cb_mz) < abs(_obs_mz - _bare_mz)
                    break
    # Positional PTM isomers share identical exact (unmodified sequence, charge, precursor m/z)
    # with Delta_m == 0 and are resolved downstream at PTM site localization. Do NOT collapse I/L:
    # I<->L variants are distinct genetic sequences (e.g. foreign orthologs) and must still compete!
    # Targets and paired decoys inherit their target's exact sorted key (row-order invariant, T/D-exchangeable).
    _comp_gid = getattr(library, "_comp_isomer_gid", None)
    if _comp_gid is None:
        _comp_gid = _dia_isomer_groups(library)
        library._comp_isomer_gid = _comp_gid
    comp_group_id = _comp_gid[prec_idx]
    return np.asarray(
        ext.compete_dia_fragments(
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(prec_idx, dtype=np.int32),
            np.ascontiguousarray(comp_group_id, dtype=np.int32),
            np.ascontiguousarray(decoy_rank, dtype=np.int32),
            np.ascontiguousarray(run_idx, dtype=np.int32),
            strip_of,
            np.ascontiguousarray(rt_apex, dtype=np.float32),
            np.ascontiguousarray(frag_areas, dtype=np.float32 if frag_areas.dtype == np.float32 else np.float64),
            np.ascontiguousarray(library.frag_offsets, dtype=np.int64),
            np.ascontiguousarray(library.frag_mz, dtype=np.float64),
            np.asarray(run_ms2_tol_ppm, dtype=np.float64),
            np.asarray(run_rt_tol_min, dtype=np.float64),
            float(sc_cut), float(floor_sc), float(max_sc), 0, int(max(1, n_threads)), float(med),
            np.ascontiguousarray(library.frag_int),
            library.mod_seq,
            np.ascontiguousarray(library.charge, dtype=np.int32),
            bool(_default_carbam_c),
            *((None, None) if mobility is None or run_mobility_tol is None else (np.ascontiguousarray(mobility, dtype=np.float32), np.asarray(run_mobility_tol, dtype=np.float64))),
        ),
        dtype=np.float64,
    )


def _odds_without_a_law(scores: np.ndarray, is_target: np.ndarray, pair_id: np.ndarray, n_searched: int = 1, m: int = _N_DECOYS_PER_TARGET) -> np.ndarray:
    """Log odds that the peaks of a run are right, if the run shows too little to learn what a score is worth: as if one of all precursors searched were there.

    A peak that n decoys outdo out of m * n_searched searched has posterior log odds -log((1 + n) * m * n_searched), plus a tiny bounded
    tie-breaker above the highest decoy. The decoys are those of the other two thirds of the pairs, so that no pair is measured by itself."""
    decoy, out = ~is_target, np.zeros(scores.size, dtype=np.float64)
    denom = max(1.0, float(max(1, m)) * float(max(1, n_searched)))
    with np.errstate(over="ignore"):
        fold = ((pair_id.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)) % np.uint64(3)
    middle, spread = float(np.median(scores)) if scores.size else 0.0, robust_mad(scores, floor=1.0)
    for f in range(3):
        mine = fold == f
        s, ds = scores[mine], np.sort(scores[~mine & decoy])
        if s.size and ds.size:
            ge = ds.size - np.searchsorted(ds, s, side="left")
            out[mine] = -np.log((1.0 + ge) * denom) + 1e-4 * np.tanh(np.maximum(0.0, s - ds[-1]) / spread)
        elif s.size:
            out[mine] = -math.log(max(2.0, denom)) + 1e-4 * np.tanh((s - middle) / spread)
    return out


def _label_free_dda_rerank_order(
    p2: dict[str, np.ndarray],
    seq_hashes: np.ndarray,
    hit_seqs: Sequence[str],
    sc_rk: np.ndarray,
) -> np.ndarray:
    """Sort DDA top-K candidates per spectrum descending by sc_rk with a strictly label-free tie-break."""
    with np.errstate(over="ignore"):
        def _sm64(x: np.ndarray) -> np.ndarray:
            z = (x + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
            z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
            z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
            return (z ^ (z >> np.uint64(31))).astype(np.uint64)

        pid_u = np.asarray(p2["pair_id"], dtype=np.int64).astype(np.uint32).astype(np.uint64)
        meta = (
            np.asarray(p2["charge"], dtype=np.int16).astype(np.uint8).astype(np.uint64)
            | (np.asarray(p2["isotope_err"], dtype=np.int16).astype(np.uint8).astype(np.uint64) << np.uint64(8))
            | (np.asarray(p2["n_mods"], dtype=np.uint8).astype(np.uint64) << np.uint64(16))
            | (np.asarray(p2["mod_type0"], dtype=np.uint8).astype(np.uint64) << np.uint64(24))
            | (np.asarray(p2["mod_pos0"], dtype=np.int16).astype(np.uint8).astype(np.uint64) << np.uint64(32))
            | (np.asarray(p2["mod_type1"], dtype=np.uint8).astype(np.uint64) << np.uint64(40))
            | (np.asarray(p2["mod_pos1"], dtype=np.int16).astype(np.uint8).astype(np.uint64) << np.uint64(48))
        )
        tie_h = _sm64(np.asarray(seq_hashes, dtype=np.uint64) ^ _sm64(pid_u) ^ _sm64(meta))
    return np.lexsort((
        p2["pair_id"],
        p2["calc_mass"],
        p2["mod_pos1"],
        p2["mod_type1"],
        p2["mod_pos0"],
        p2["mod_type0"],
        p2["n_mods"],
        p2["isotope_err"],
        p2["charge"],
        np.asarray(hit_seqs, dtype=object),
        tie_h,
        -sc_rk,
        p2["spec_idx"],
    ))


_TMT_KITS = {
    "tmt10": (
        229.162932,
        [
            ("126", 126.127726), ("127N", 127.124761), ("127C", 127.131081),
            ("128N", 128.128116), ("128C", 128.134436), ("129N", 129.131471),
            ("129C", 129.137790), ("130N", 130.134825), ("130C", 130.141145),
            ("131", 131.138180),
        ],
    ),
    "tmt11": (
        229.162932,
        [
            ("126", 126.127726), ("127N", 127.124761), ("127C", 127.131081),
            ("128N", 128.128116), ("128C", 128.134436), ("129N", 129.131471),
            ("129C", 129.137790), ("130N", 130.134825), ("130C", 130.141145),
            ("131N", 131.138180), ("131C", 131.144499),
        ],
    ),
    "tmtpro": (
        304.207146,
        [
            ("126", 126.127726), ("127N", 127.124761), ("127C", 127.131081),
            ("128N", 128.128116), ("128C", 128.134436), ("129N", 129.131471),
            ("129C", 129.137790), ("130N", 130.134825), ("130C", 130.141145),
            ("131N", 131.138180), ("131C", 131.144499), ("132N", 132.141535),
            ("132C", 132.147855), ("133N", 133.144890), ("133C", 133.151210),
            ("134N", 134.148245),
        ],
    ),
}
_TMT_KITS["tmt18"] = (
    304.207146,
    list(_TMT_KITS["tmtpro"][1]) + [("134C", 134.154565), ("135N", 135.151600)],
)
_TMT_KITS["tmt16"] = _TMT_KITS["tmtpro"]
_TMT_KITS["tmtpro18"] = _TMT_KITS["tmt18"]

_BUILTIN_VAR_MODS: dict[str, tuple[int, str, float]] = {
    "acetyl@n-term": (1, "", 42.010565),
    "acetylation@n-term": (1, "", 42.010565),
    "acetyl@k": (0, "K", 42.010565),
    "deamidation@nq": (0, "NQ", 0.984016),
    "deamidated@nq": (0, "NQ", 0.984016),
    "deamidation@n": (0, "N", 0.984016),
    "deamidation@q": (0, "Q", 0.984016),
    "carbamyl@n-term": (1, "", 43.005814),
    "carbamylation@n-term": (1, "", 43.005814),
    "glygly@k": (0, "K", 114.042927),
    "ubiquitin@k": (0, "K", 114.042927),
    "methyl@kr": (0, "KR", 14.015650),
    "methyl@k": (0, "K", 14.015650),
    "dimethyl@kr": (0, "KR", 28.031300),
    "dimethyl@k": (0, "K", 28.031300),
    "pyroglu@q": (1, "Q", -17.026549),
    "pyroglu@e": (1, "E", -18.010565),
}
_VALID_AA_CHARS = set("ACDEFGHIKLMNPQRSTVWY")


def _parse_modifications_ext(
    modifications: Sequence[str] | None,
) -> tuple[bool, bool, bool, bool, list[tuple[int, str, float]], list[tuple[str, float]], str | None]:
    """Parse biological modification list into built-in flags, custom variable/static specs, and optional TMT kit."""
    if modifications is None:
        return True, False, False, True, [], [], None
    ox_m = False
    phos = False
    pala = False
    carbam = True
    cvar: list[tuple[int, str, float]] = []
    cstat: list[tuple[str, float]] = []
    tmt_kit: str | None = None
    for m in modifications:
        raw = str(m).strip()
        tok = raw.lower()
        if tok in ("oxidation@m", "ox@m", "oxidation"):
            ox_m = True
        elif tok in ("phospho@sty", "phospho", "phosphorylation"):
            phos = True
        elif tok in ("phospho@a", "pala", "phospho_ala_decoy"):
            pala = True
        elif tok in ("no_carbamidomethyl", "noc"):
            carbam = False
        elif tok in ("carbamidomethyl@c", "carbamidomethyl"):
            carbam = True
        elif tok in _TMT_KITS:
            if tmt_kit is not None:
                raise ValueError(f"Duplicate or conflicting TMT kit specified: {tmt_kit} vs {m}")
            tmt_kit = "tmtpro" if tok == "tmt16" else ("tmt18" if tok == "tmtpro18" else tok)
            mass_tag = _TMT_KITS[tmt_kit][0]
            cstat.append(("K", mass_tag))
            cstat.append(("N-term", mass_tag))
        elif tok in _BUILTIN_VAR_MODS:
            cvar.append(_BUILTIN_VAR_MODS[tok])
        elif "@" in raw and ":" in raw.split("@", 1)[1]:
            is_static = tok.startswith("static:")
            body = raw[7:].strip() if is_static else raw
            _, rhs = body.split("@", 1)
            tgt_raw, mass_s = rhs.rsplit(":", 1)
            tgt_raw = tgt_raw.strip()
            try:
                mass_v = float(mass_s.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid modification mass in specification: {m}") from exc
            if not math.isfinite(mass_v) or abs(mass_v) > 2000.0 or mass_v == 0.0:
                raise ValueError(f"Out-of-range modification mass in specification: {m}")
            tl = tgt_raw.lower()
            if is_static:
                if tl in ("n-term", "nterm"):
                    cstat.append(("N-term", mass_v))
                elif tl in ("c-term", "cterm"):
                    cstat.append(("C-term", mass_v))
                else:
                    res = tgt_raw.upper()
                    if not res or not set(res).issubset(_VALID_AA_CHARS):
                        raise ValueError(f"Invalid static modification residues in specification: {m}")
                    cstat.append((res, mass_v))
            else:
                if tl in ("n-term", "nterm"):
                    cvar.append((1, "", mass_v))
                elif tl in ("c-term", "cterm"):
                    cvar.append((2, "", mass_v))
                elif tl.startswith("n-term:"):
                    res = tgt_raw.split(":", 1)[1].strip().upper()
                    if not res or not set(res).issubset(_VALID_AA_CHARS):
                        raise ValueError(f"Invalid N-term modification residues in specification: {m}")
                    cvar.append((1, res, mass_v))
                elif tl.startswith("c-term:"):
                    res = tgt_raw.split(":", 1)[1].strip().upper()
                    if not res or not set(res).issubset(_VALID_AA_CHARS):
                        raise ValueError(f"Invalid C-term modification residues in specification: {m}")
                    cvar.append((2, res, mass_v))
                else:
                    res = tgt_raw.upper()
                    if not res or not set(res).issubset(_VALID_AA_CHARS):
                        raise ValueError(f"Invalid variable modification residues in specification: {m}")
                    cvar.append((0, res, mass_v))
        else:
            raise ValueError(f"Unknown modification specification: {m}")
    _seen_cvar: set[tuple[int, str, int]] = set()
    for _site, _res, _mv in cvar:
        _k = (int(_site), ''.join(sorted(set(str(_res)))), int(round(float(_mv) * 1e4)))
        if _k in _seen_cvar:
            raise ValueError(f'Duplicate variable modification specification: site={_site} res={_res} mass={_mv}')
        _seen_cvar.add(_k)
    return ox_m, phos, pala, carbam, cvar, cstat, tmt_kit



_ENZYME_TABLE: dict[str, tuple[str, int, int, int, int]] = {
    "trypsin": ("trypsin", 0, 7, 35, 2),
    "semi-tryptic": ("semi-tryptic", 1, 7, 35, 2),
    "semitryptic": ("semi-tryptic", 1, 7, 35, 2),
    "lysc": ("lysc", 2, 7, 35, 2),
    "lys-c": ("lysc", 2, 7, 35, 2),
    "chymotrypsin": ("chymotrypsin", 3, 7, 35, 2),
    "gluc": ("gluc", 4, 7, 35, 2),
    "glu-c": ("gluc", 4, 7, 35, 2),
    "nonspecific": ("nonspecific", 5, 8, 15, 0),
    "non-specific": ("nonspecific", 5, 8, 15, 0),
    "hla": ("nonspecific", 5, 8, 15, 0),
    "hla-i": ("nonspecific", 5, 8, 15, 0),
    "aspn": ("aspn", 6, 7, 35, 2),
    "asp-n": ("aspn", 6, 7, 35, 2),
    "asp_n": ("aspn", 6, 7, 35, 2),
    "argc": ("argc", 7, 7, 35, 2),
    "arg-c": ("argc", 7, 7, 35, 2),
    "arg_c": ("argc", 7, 7, 35, 2),
    "none": ("none", 8, 7, 35, 0),              # the .fasta file lists peptides
}


def _parse_enzyme(enzyme: str | None) -> tuple[str, int, int, int, int]:
    """Parse protease/digestion assay into (canonical_name, code, min_len, max_len, max_missed)."""
    if enzyme is None:
        return _ENZYME_TABLE["trypsin"]
    tok = str(enzyme).strip().lower()
    if tok not in _ENZYME_TABLE:
        raise ValueError(
            f"Unknown enzyme specification: {enzyme!r}. "
            "Supported: trypsin, semi-tryptic, lysc, chymotrypsin, gluc, aspn, argc, nonspecific (hla), none (the FASTA file lists peptides)."
        )
    return _ENZYME_TABLE[tok]


def _phospho_mod_codes(cvar: Sequence[tuple[int, str, float]]) -> np.ndarray:
    """Return all uint8 mod_type codes corresponding to phosphorylation (built-in 2/3 + matching custom mods)."""
    codes = [2, 3]
    for i, (site, res, mass) in enumerate(cvar):
        if site == 0 and abs(float(mass) - 79.966331) <= 0.002 and any(c in "STYA" for c in res):
            codes.append(4 + i)
    return np.asarray(codes, dtype=np.int32)


def _parse_modifications(modifications: Sequence[str] | None) -> tuple[bool, bool, bool, bool]:
    """Backward-compatible 4-tuple wrapper around _parse_modifications_ext."""
    ox_m, phos, pala, carbam, _, _, _ = _parse_modifications_ext(modifications)
    return ox_m, phos, pala, carbam


_DDA_SHARD_OCC_THRESHOLD = 12_000_000
_DDA_SHARD_TARGET_OCC = 8_000_000.0


def _merge_dda_p2_top5(chunks: list[dict[str, Any]], top_k: int = 5) -> dict[str, Any]:
    """Merge shard-local shortlists. Only tied scores need a label-free tie key."""
    parts = [c for c in chunks if len(c["spec_idx"])]
    if len(parts) < 2:
        return (parts or chunks)[0] if chunks else {"spec_idx": np.empty(0, dtype=np.int32)}
    keys = [k for k in parts[0] if isinstance(parts[0][k], np.ndarray)]
    cat = {k: np.concatenate([c[k] for c in parts]) for k in keys}
    sp = cat.get("query_idx", cat["spec_idx"])
    sc = cat["comb_score"]
    seq = [s for c in parts for s in c["_hit_seq"]]
    il = [s for c in parts for s in c["_target_il"]]
    order = np.lexsort((-sc, sp))
    q = sp[order]
    score = sc[order]
    adjacent = (q[1:] == q[:-1]) & ((score[1:] == score[:-1]) | (np.isnan(score[1:]) & np.isnan(score[:-1])))
    if adjacent.any():
        tied = np.flatnonzero(np.r_[adjacent, False] | np.r_[False, adjacent])
        rows = order[tied]
        def tie(i: int) -> int:
            text = (f"{seq[i]}|{int(cat['charge'][i])}|{int(cat['isotope_err'][i])}|{int(cat['n_mods'][i])}|"
                    f"{int(cat['mod_type0'][i])}:{int(cat['mod_pos0'][i])}|{int(cat['mod_type1'][i])}:{int(cat['mod_pos1'][i])}|"
                    f"{round(float(cat['calc_mass'][i]) * 1e4)}")
            return int.from_bytes(hashlib.blake2b(text.encode("ascii", errors="replace"), digest_size=8).digest(), "little")
        h = np.fromiter(map(tie, rows.tolist()), dtype=np.uint64, count=rows.size)
        order[tied] = rows[np.lexsort((h, -sc[rows], sp[rows]))]

    # Query and raw sequence identify a candidate, across all modifications and charges.
    # Both the winner and the runner-up are needed for deltas even if only one is returned.
    selected = ~pd.DataFrame({"q": q, "s": np.asarray(seq, dtype=object)[order]}).duplicated().to_numpy()
    order = order[selected]
    q = q[selected]
    start = np.r_[0, np.flatnonzero(q[1:] != q[:-1]) + 1]
    lengths = np.diff(np.r_[start, q.size])
    first = np.repeat(start, lengths)
    rank = np.arange(order.size) - first
    keep = rank < top_k
    ki = order[keep]
    rival = order[first]
    match = lengths > 1
    rival[start[match]] = order[start[match] + 1]
    rival[start[~match]] = -1
    rival = rival[keep]
    alone = rival < 0
    out: dict[str, Any] = {k: cat[k][ki] for k in keys}
    out["rank"] = rank[keep].astype(np.int32)
    for k, delta in (("comb_score", "delta_next"), ("xcorr", "delta_xcorr"), ("poisson_ll", "delta_poisson")):
        if k not in cat or (k != "comb_score" and delta not in cat):
            continue
        curr = cat[k][ki].astype(np.float64, copy=False)
        ref = cat[k][rival].astype(np.float64, copy=False)
        ref[alone] = 0.0
        diff = curr - ref
        if k == "xcorr":
            diff /= np.fmax(0.5, np.abs(curr))
        out[delta] = diff
    out["_hit_seq"] = [seq[i] for i in ki.tolist()]
    out["_target_il"] = [il[i] for i in ki.tolist()]
    return out


class _ShardNumbers:
    """Stable global numbers in registration order, indexed by sorted local ids."""

    def __init__(self) -> None:
        self.parts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.count = 0

    def inverse(self) -> tuple[np.ndarray, np.ndarray]:
        """Project global pair numbers back to their shard and local identity for DIA."""
        shard = np.empty(self.count, dtype=np.int32)
        local = np.empty(self.count, dtype=np.int64)
        for s, (key, number) in self.parts.items():
            shard[number] = s
            local[number] = key
        return shard, local

    def register(self, shard: int, unique: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # The keys are unique in this call. Old registrations (including losing
        # matches of earlier passes) must not be renumbered by a later traversal.
        out = np.empty(unique.size, dtype=np.int32)
        known = self.parts.get(shard)
        if known is None:
            missing = np.arange(unique.size)
        else:
            key, number = known
            pos = np.minimum(np.searchsorted(key, unique), key.size - 1)
            out[:] = number[pos]
            missing = np.flatnonzero(key[pos] != unique)
        if missing.size:
            end = self.count + missing.size
            if end > np.iinfo(np.int32).max:
                raise OverflowError("too many distinct reported peptides")
            out[missing] = np.arange(self.count, end, dtype=np.int32)
            self.count = end
            k, v = unique[missing], out[missing]
            if known is not None:
                k, v = np.concatenate([known[0], k]), np.concatenate([known[1], v])
            by_id = np.argsort(k)
            self.parts[shard] = k[by_id], v[by_id]
        return out, missing


class _DdaDatabase:
    """Digest of one FASTA file: a single database, or disjoint I/L-hash shards built on demand.

    Large digests share a reusable index over all passes. I/L peptide deduplication
    and mass calibration are global, while spec_z and log_cand_cnt belong to each shard."""

    def __init__(
        self, names: list[str], seqs: list[str], enzyme: tuple[str, int, int, int, int], ox_m: bool, phos: bool, pala: bool,
        carbam: bool, cvar: list[tuple[int, str, float]], cstat: list[tuple[str, float]], n_threads: int, displaced_decoys: bool = False,
        decoy_seed: int = 0,
    ) -> None:
        _, enz_code, min_len, max_len, max_missed = enzyme
        self.displaced_decoys = displaced_decoys
        self.decoy_seed = int(decoy_seed) & 0xFFFFFFFFFFFFFFFF
        max_var = 2 if (ox_m or phos or pala or cvar) else 0
        self._args = (
            names, seqs, min_len, max_len, max_missed, _N_DECOYS_PER_TARGET,
            ox_m, phos, pala, max_var, carbam, enz_code == 0, n_threads, cvar, cstat, enz_code,
        )
        self.phospho, self._carbam, self._n_threads = phos, carbam, n_threads
        tot_aa = sum(len(s) for s in seqs)
        est_raw_occ = 0
        mod_mult = (2 if (ox_m or cvar) else 1) * (4 if phos else 1)
        if enz_code == 5:
            est_raw_occ = tot_aa * max(1, max_len - min_len + 1) * mod_mult
        elif enz_code == 1:
            _re_tryp = re.compile(r"[KR](?!P)")
            _s_occ = 0
            for _seq in seqs:
                _n = len(_seq)
                if _n < min_len:
                    continue
                _cuts = [0]
                _cuts.extend(m.end() for m in _re_tryp.finditer(_seq, 0, _n - 1))
                _cuts.append(_n)
                _nc = len(_cuts) - 1
                for _ci in range(_nc):
                    _st = _cuts[_ci]
                    _cj_end = min(_nc, _ci + max_missed + 1)
                    for _cj in range(_ci, _cj_end):
                        _L = _cuts[_cj + 1] - _st
                        if _L < min_len:
                            continue
                        _s_occ += (2 * (_L - min_len) + 1) if _L <= max_len else (2 * (max_len - min_len + 1))
            est_raw_occ = _s_occ
        self.n_shards = 1
        if est_raw_occ > _DDA_SHARD_OCC_THRESHOLD:
            self.n_shards = min(32, max(2, int(math.ceil(est_raw_occ / _DDA_SHARD_TARGET_OCC))))
        self._partitions = ext._DigestPartitions() if self.n_shards > 1 else None
        self.db: Any | None = None
        self.protein_names = list(names)
        self.pep_offsets = np.zeros(1, dtype=np.int64)
        self.pep_proteins = np.zeros(0, dtype=np.int32)
        self._searched = np.zeros(len(names), dtype=np.int64)       # peptides of every protein
        self._n_searched = 0
        self.n_pairs = 0
        self.n_peptidoforms = 0
        self.residue_masses: Any = None
        self.mod_masses = np.zeros(256, dtype=np.float64)
        self._counted: set[int] = set()
        self._peptide_ids = _ShardNumbers()
        self._pair_ids = _ShardNumbers()
        self._target_text: dict[int, str] = {}
        self._op_sizes: list[np.ndarray] = []
        self._op_proteins: list[np.ndarray] = []
        if self.n_shards == 1:
            self.db = ext.build_digest_db(*self._args, 0, 1, displaced_decoys=displaced_decoys, decoy_seed=self.decoy_seed)
            self.pep_offsets, self.pep_proteins = self.db.pep_prot_csr()
            self._count(self.db, 0)

    def target_il_map(self, peptides: np.ndarray) -> dict[int, str]:
        """I/L-normalised sequence by observed peptide id for protein inference."""
        if self.db is not None:
            ids = np.unique(peptides).tolist()
            return dict(zip(ids, self.db.get_target_peps_il(ids)))
        return self._target_text

    def search_space(self) -> SearchSpace:
        return SearchSpace(self.pep_offsets, self.pep_proteins, self._searched, self._n_searched)

    def open_shard(self, shard: int) -> Any:
        if self.db is not None:
            return self.db
        db = ext.build_digest_db(*self._args, shard, self.n_shards, displaced_decoys=self.displaced_decoys, _partitions=self._partitions, decoy_seed=self.decoy_seed)
        self._count(db, shard)
        return db

    def _count(self, db: Any, shard: int) -> None:
        if shard in self._counted:
            return
        self._counted.add(shard)
        offset, protein = (self.pep_offsets, self.pep_proteins) if self.db is not None else db.pep_prot_csr()
        self._searched += np.bincount(protein, minlength=self._searched.size)
        self._n_searched += offset.size - 1
        self.n_pairs += int(db.n_pairs)
        self.n_peptidoforms += int(db.n_peptidoforms())
        if shard == 0:
            self.protein_names = db.protein_names
            self.residue_masses = db.residue_masses()
            self.mod_masses = np.asarray(db.variable_mod_masses())

    def _on_every_part(self, search: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
        """Top five distinct sequences per query over the whole database, folding shard by shard."""
        if self.db is not None:
            return search(self.db)
        best: dict[str, Any] | None = None
        for shard in range(self.n_shards):
            db = self.open_shard(shard)
            cur = self._globalize(search(db), db, shard)
            del db
            best = cur if best is None else _merge_dda_p2_top5([best, cur], top_k=5)
            del cur
        if self._op_sizes:
            self.pep_offsets = np.r_[np.int64(0), np.cumsum(np.concatenate(self._op_sizes))]
            self.pep_proteins = np.concatenate(self._op_proteins)
        return best if best is not None else {"spec_idx": np.empty(0, dtype=np.int32)}

    def search(self, run: Any, is_hr: bool, spacing: float) -> tuple[dict[str, Any], MassCalibration]:
        """Calibrate the mass errors on part of the spectra across the full database, then search the instrument's precursors."""
        wide_ppm = 40.0 if is_hr else 0.0
        wide_da = 0.002 if is_hr else 0.55
        wide = self._on_every_part(
            lambda db: ext.search_dda(
                run, db, 35.0, 0.0, wide_ppm, wide_da,
                0.0, 0.0, -1, 2, 2, 4, 1, self._carbam, self.phospho, self._n_threads,
                0.0, 0.0, 0.0, (0.0, 0.0, 0.0, 0.0), 2500, False,
            )
        )
        # Global hits already carry their strings. Only the one-part form needs a lookup.
        cal = mixture_calibration(
            run, self.db, self.residue_masses, self.mod_masses, wide,
            calibrate_dda_mass(wide, is_hr, spacing, wide_precursor=35.0),
            35.0, wide_ppm, wide_da,
        )
        del wide
        hits = self._on_every_part(
            lambda db: ext.search_dda(
                run, db, cal.pre_tol_ppm, cal.pre_shift_ppm,
                cal.frag_tol_ppm, cal.frag_tol_da,
                cal.frag_shift_ppm, cal.frag_shift_da,
                -1, 2, 2, 4, 5, self._carbam, self.phospho, self._n_threads,
                cal.pre_sigma_ppm, cal.frag_sigma_ppm, cal.frag_sigma_da,
                cal.iso_log_prior, 0, False,
            )
        )
        return hits, cal

    def search_further(self, run: Any, cal: MassCalibration, unmixed: Any) -> Iterator[dict[str, Any]]:
        """Search the further precursors of every spectrum against the peaks that are left.

        Every candidate gets a rough score; queries that score below the typical decoy go no further. The hits come in
        blocks, so that their memory does not grow with the run; a sharded database gives them all at once."""
        settings = ext.SearchSettings(
            cal.pre_tol_ppm, cal.pre_shift_ppm, cal.frag_tol_ppm, cal.frag_tol_da, cal.frag_shift_ppm, cal.frag_shift_da,
            -1, 2, 2, 4, self.phospho, cal.pre_sigma_ppm, cal.frag_sigma_ppm, cal.frag_sigma_da, cal.iso_log_prior,
        )
        n = len(unmixed)

        def in_blocks(db: Any, block: int) -> Iterator[dict[str, Any]]:
            rough = ext.rough_search(run, db, settings, unmixed, self._n_threads)
            rough.drop_below_typical_decoy(db)
            for first in range(0, n, block):
                yield ext.full_search(run, db, settings, unmixed, rough, first, min(first + block, n), 5, self._n_threads)

        if self.db is not None:
            yield from in_blocks(self.db, _QUERY_BLOCK)
        elif n > 0:
            yield self._on_every_part(lambda db: next(in_blocks(db, n)))

    def _globalize(self, hits: dict[str, Any], db: Any, shard: int) -> dict[str, Any]:
        """Attach sequences and replace shard-local peptide and pair numbers by global ones."""
        n = len(hits["spec_idx"])
        if n == 0:
            hits["_hit_seq"] = []
            hits["_target_il"] = []
            return hits
        u_sids, s_inv = np.unique(hits["seq_idx"], return_inverse=True)
        u_sqs = db.get_sequences(u_sids.tolist())
        hits["_hit_seq"] = [u_sqs[k] for k in s_inv.tolist()]
        u_ops, o_inv = np.unique(hits["orig_pep_id"], return_inverse=True)
        u_tils = db.get_target_peps_il(u_ops.tolist())
        hits["_target_il"] = [u_tils[k] for k in o_inv.tolist()]
        # The partition hash assigns each normalized peptide to exactly one shard.
        # Peptide numbers follow sorted local id; pair numbers follow hit order.
        g_ops, new = self._peptide_ids.register(shard, u_ops)
        if new.size:
            off, ids = db.pep_prot_csr()
            local = u_ops[new]
            sizes = off[local + 1] - off[local]
            start = np.cumsum(sizes) - sizes
            take = np.repeat(off[local] - start, sizes) + np.arange(sizes.sum())
            self._op_sizes.append(sizes)
            self._op_proteins.append(ids[take])
        hits["orig_pep_id"] = g_ops[o_inv]
        p_inv, pairs = pd.factorize(hits["pair_id"], sort=False)
        g_pairs, _ = self._pair_ids.register(shard, pairs)
        hits["pair_id"] = g_pairs[p_inv]
        return hits

    def sequences(self, hits: dict[str, Any]) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Unique hit sequences, the index of every hit into them, and the cross-validation family of every hit."""
        if self.db is not None:
            uniq_sids, inv = np.unique(hits["seq_idx"], return_inverse=True)
            uniq_op, op_inv = np.unique(hits["orig_pep_id"], return_inverse=True)
            # Order-independent family IDs from the I/L target sequence (shared by a target and its decoys)
            family = sequence_cv_group_ids(self.db.get_target_peps_il(uniq_op.tolist()))[op_inv]
            return self.db.get_sequences(uniq_sids.tolist()), inv, family
        number: dict[str, int] = {}
        inv = np.asarray([number.setdefault(s, len(number)) for s in hits.pop("_hit_seq")], dtype=np.int64)
        # Protein inference sees the shortlists after the whole-database merge,
        # not the much larger union of shard-local contenders.
        target = hits.pop("_target_il")
        self._target_text.update(zip(hits["orig_pep_id"].tolist(), target))
        return list(number), inv, sequence_cv_group_ids(target)

    def protein_label(self, orig_pep_id: int, decoy_rank: int) -> str:
        lo, hi = int(self.pep_offsets[orig_pep_id]), int(self.pep_offsets[orig_pep_id + 1])
        label = ";".join(self.protein_names[x] for x in self.pep_proteins[lo:hi].tolist())
        return label if decoy_rank == 0 else f"DECOY_{decoy_rank}|{label}"


def _dda_match_frame(
    hits: dict[str, Any], database: _DdaDatabase, run: Any, run_id: str, r_i: int, rt: OofRtModel | tuple[float, float],
    cal: MassCalibration, cvar: list[tuple[int, str, float]], n_threads: int, known: np.ndarray | None = None,
    sequences: tuple[list[str], np.ndarray, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, OofRtModel, np.ndarray]:
    """Best candidate of every query with its full evidence.

    `rt` is the retention-time model of the run or, for the first search, the time range over which to fit one out
    of fold on these matches, or on the hits that are `known` from an earlier look. Returns the matches, their
    cross-validation families, the model, and which of the hits every match is."""
    n_h = len(hits["spec_idx"])
    uniq_seqs, sid_inv, cv_gid_all = database.sequences(hits) if sequences is None else sequences
    irts = ext.analytical_irts(uniq_seqs)[sid_inv]
    rts = hits["rt_min"].astype(np.float64)
    comb_all = hits["comb_score"]
    is_t_all = hits["decoy_rank"] == 0
    rt_folds = assign_group_folds(cv_gid_all, n_folds=3)
    _kind0, _kind1 = mod_kind(hits["mod_type0"]), mod_kind(hits["mod_type1"])
    _pos0, _pos1 = hits["mod_pos0"].astype(np.int16), hits["mod_pos1"].astype(np.int16)
    n_ox_m = (_kind0 == 1).astype(np.int32) + (_kind1 == 1).astype(np.int32)
    _ph_rt_codes = _phospho_mod_codes(cvar)
    n_phos_m = np.isin(_kind0, _ph_rt_codes).astype(np.int32) + np.isin(_kind1, _ph_rt_codes).astype(np.int32)
    _extra_codes = [4 + i for i in range(len(cvar)) if (4 + i) not in _ph_rt_codes]
    _extra_mod_cols: list[np.ndarray] = []
    for _kc in _extra_codes:
        _extra_mod_cols.append(((_kind0 == _kc) & (_pos0 == 0)).astype(np.int32) + ((_kind1 == _kc) & (_pos1 == 0)).astype(np.int32))
        _extra_mod_cols.append(((_kind0 == _kc) & (_pos0 > 0)).astype(np.int32) + ((_kind1 == _kc) & (_pos1 > 0)).astype(np.int32))
    extra_mods_rt = np.column_stack(_extra_mod_cols).astype(np.float64) if _extra_mod_cols else None
    _mod_pos_2 = np.column_stack([_pos0, _pos1])
    _mod_type_2 = np.column_stack([_kind0, _kind1]).astype(np.uint8)
    charge = hits["charge"].astype(np.int32)
    if run.has_mobility:
        # The mobility of a precursor as the survey scan shows it, else that of the middle of its fragment spectrum.
        meta_mob, spec = run.metadata(), hits["spec_idx"]
        mono = (hits["calc_mass"].astype(np.float64) / charge + _MASS_PROTON) * (1.0 + 1e-6 * cal.pre_shift_ppm)
        seen_mob = np.asarray(ext.survey_mobility(run, spec, mono, cal.pre_tol_ppm), dtype=np.float64)
        seen_mob = np.where(np.isfinite(seen_mob), seen_mob, 0.5 * (np.asarray(meta_mob["mobility_lo"])[spec] + np.asarray(meta_mob["mobility_hi"])[spec]))
        surface = mobility_index(hits["calc_mass"], charge)
    # Where decoys test the modification, every kind of form has its own error rate.
    form_group = peptidoform_strata(np.zeros(n_h, dtype=np.uint8), np.column_stack([_kind0, _kind1])) if database.displaced_decoys else np.zeros(n_h, dtype=np.int32)
    if isinstance(rt, tuple):
        # Fit strictly out-of-fold ridge RT model on rank-0 target anchors selected strictly inside each training fold!
        r0_idx = np.flatnonzero(hits["rank"] == 0)
        per_fold_anch = []
        for _f in range(3):
            tr_all = r0_idx[rt_folds[r0_idx] != _f]
            am_f = np.zeros(n_h, dtype=bool)
            if known is not None:
                am_f[known[rt_folds[known] != _f]] = True
                per_fold_anch.append(am_f)
                continue
            for g in np.unique(form_group[tr_all]).tolist():
                tr_r0 = tr_all[form_group[tr_all] == g]
                if tr_r0.size < 10:
                    continue
                qf, wf = multi_knockoff_qvalues(
                    comb_all[tr_r0] + 0.5 * hits["delta_next"][tr_r0],
                    is_t_all[tr_r0], hits["pair_id"][tr_r0], _N_DECOYS_PER_TARGET,
                )
                sel = tr_r0[wf & is_t_all[tr_r0] & (qf <= 0.01)]
                am_f[sel] = True
            per_fold_anch.append(am_f)
        rt_pred, rt_model = fit_rt_model(uniq_seqs, sid_inv, rts, irts, n_ox_m, n_phos_m, charge, rt_folds, per_fold_anch, rt[0], rt[1], n_threads, extra_mods=extra_mods_rt)
        if run.has_mobility:
            ends = 1e3 * float(np.min(meta_mob["mobility_lo"])), 1e3 * float(np.max(meta_mob["mobility_hi"]))
            mob_pred, rt_model.mobility = fit_rt_model(uniq_seqs, sid_inv, 1e3 * seen_mob, surface, n_ox_m, n_phos_m, charge, rt_folds, per_fold_anch, *ends, n_threads, extra_mods=extra_mods_rt)
    else:
        rt_model = rt
        rt_pred = rt_model.predict(
            ext.featurize_peptides_rt(uniq_seqs, n_threads), ext.terminal_hydrophobicity(uniq_seqs), sid_inv, irts, n_ox_m, n_phos_m, charge, rt_folds, n_threads,
            sequences=uniq_seqs, extra_mods=extra_mods_rt,
        )
        if rt_model.mobility is not None:
            mob_pred = rt_model.mobility.predict(
                ext.featurize_peptides_rt(uniq_seqs, n_threads), ext.terminal_hydrophobicity(uniq_seqs), sid_inv, surface, n_ox_m, n_phos_m, charge, rt_folds, n_threads,
                sequences=uniq_seqs, extra_mods=extra_mods_rt,
            )
    if rt_model.valid:
        rt_sig_row = np.full(n_h, rt_model.sigma, dtype=np.float64)
        _fg_all = peptidoform_strata(np.zeros(n_h, dtype=np.uint8), np.column_stack([_kind0, _kind1]))
        if isinstance(rt, tuple):
            _anch_any = np.any(per_fold_anch, axis=0)
            _sig_map: dict[int, float] = {}
            for _gv in np.unique(_fg_all).tolist():
                _mg = _anch_any & (_fg_all == _gv)
                _ng = int(_mg.sum())
                if _ng >= 5:
                    _sg = robust_mad(rts[_mg] - rt_pred[_mg], floor=1e-3 * max(1e-6, rt[1] - rt[0]))
                    # Empirical-Bayes variance shrinkage toward global rt_model.sigma (nu0 = 5)
                    _s_eb = math.sqrt((5.0 * rt_model.sigma * rt_model.sigma + _ng * _sg * _sg) / (5.0 + _ng))
                    _sig_map[int(_gv)] = max(rt_model.sigma, _s_eb)
                    rt_sig_row[_fg_all == _gv] = _sig_map[int(_gv)]
            rt_model.sigma_by_group = _sig_map
        elif rt_model.sigma_by_group:
            for _gv, _sv in rt_model.sigma_by_group.items():
                rt_sig_row[_fg_all == _gv] = _sv
        rt_z_all = np.abs(rts - rt_pred) / rt_sig_row
        if isinstance(rt, tuple) and np.unique(_fg_all).size > 1:
            _anch_any = np.any(per_fold_anch, axis=0)
            _seen_fg = np.unique(_fg_all[_anch_any])
            unknown = ~np.isin(_fg_all, _seen_fg)
            if unknown.any():
                if database.displaced_decoys:
                    anywhere = (rt[1] - rt[0]) / (math.sqrt(2.0 * math.pi) * rt_model.sigma)
                    rt_z_all[unknown] = 2.0 * math.sqrt(max(0.0, math.sqrt(max(1.0, anywhere)) - 1.0))
                else:
                    rt_z_all[unknown] = 0.0
        # Smooth heavy-tailed RT log-likelihood penalty (-2.0 * log(1 + (z/2)^2)) for top-1 selection among top-5 candidates
        ll_rt = -2.0 * np.log1p(0.25 * rt_z_all * rt_z_all)
    else:
        rt_z_all = np.zeros(n_h, dtype=np.float64)
        ll_rt = np.zeros(n_h, dtype=np.float64)
    mob_z = np.zeros(n_h, dtype=np.float64)
    if rt_model.mobility is not None and rt_model.mobility.valid:
        mob_z = np.abs(1e3 * seen_mob - mob_pred) / rt_model.mobility.sigma
        ll_rt = ll_rt - 2.0 * np.log1p(0.25 * mob_z * mob_z)

    # Select single best candidate per query using comb + ll_rt and recompute delta_next within kept top-5
    sc_rk = comb_all + ll_rt
    sp_all = hits["query_idx"]
    ord_rk = np.lexsort((-sc_rk, sp_all))
    sp_ord = sp_all[ord_rk]
    sc_ord = sc_rk[ord_rk]
    if ord_rk.size > 1:
        tie_adj = (sp_ord[1:] == sp_ord[:-1]) & (sc_ord[1:] == sc_ord[:-1])
        if bool(tie_adj.any()):
            tie_specs = np.unique(sp_ord[:-1][tie_adj])
            tie_mask = np.isin(sp_ord, tie_specs)
            tie_pos = np.flatnonzero(tie_mask)
            sub_idx = ord_rk[tie_pos]
            u_ts, inv_ts = np.unique(sid_inv[sub_idx], return_inverse=True)
            u_tseq = [uniq_seqs[i] for i in u_ts.tolist()]
            u_tsh = ext.blake2b_64(u_tseq)
            sub_seqs = [u_tseq[i] for i in inv_ts.tolist()]
            tie_keys = ("pair_id", "charge", "isotope_err", "n_mods",
                        "mod_type0", "mod_pos0", "mod_type1", "mod_pos1", "calc_mass")
            p2_sub = {k: hits[k][sub_idx] for k in tie_keys}
            p2_sub["spec_idx"] = sp_all[sub_idx]
            ord_sub = _label_free_dda_rerank_order(p2_sub, u_tsh[inv_ts], sub_seqs, sc_rk[sub_idx])
            ord_rk[tie_pos] = sub_idx[ord_sub]
            sp_ord = sp_all[ord_rk]
    is_first = np.concatenate(([True], sp_ord[1:] != sp_ord[:-1]))
    first_pos = np.flatnonzero(is_first)
    pick = ord_rk[first_pos]
    # Compute runner-up RT-adjusted comb (distinct sequence already guaranteed in top-5)
    nxt_pos = np.minimum(first_pos + 1, ord_rk.size - 1)
    has_nxt = (first_pos + 1 < ord_rk.size) & (sp_ord[nxt_pos] == sp_ord[first_pos])
    dn_new = np.where(has_nxt, sc_rk[pick] - sc_rk[ord_rk[nxt_pos]], hits["delta_next"][pick])
    p2 = {k: v[pick] for k, v in hits.items()}
    p2["delta_next"] = dn_new
    ms1_cos, ms1_ppm, ms1_log_i, ms1_dt = ext.compute_dda_ms1_xic(
        run, p2["spec_idx"], p2["calc_mass"], p2["charge"],
        cal.pre_shift_ppm, cal.pre_tol_ppm, n_threads,
    )
    hit_seqs = [uniq_seqs[i] for i in sid_inv[pick].tolist()]
    comb_s = sc_rk[pick]
    base_s = comb_s + 0.5 * dn_new
    n_h = len(pick)

    # Build dimensionless feature matrix for rescoring
    abs_pre_z = np.abs(p2["pre_ppm"]) / max(0.5, cal.pre_sigma_ppm)
    spread = np.asarray(p2["spec_score_std"], dtype=np.float64)
    spec_z = np.divide(p2["comb_score"] - p2["spec_score_mean"], spread, out=np.zeros(n_h, dtype=np.float64), where=spread > 1e-6)
    frac_matched = (p2["n_b"] + p2["n_y"] + p2["n_b2"] + p2["n_y2"]) / np.maximum(1.0, p2["n_theo"])
    frame = pd.DataFrame({
        "run_idx": np.full(n_h, r_i, dtype=np.int32),
        "run_id": run_id,
        "spec_idx": p2["spec_idx"],
        "scan_num": p2["scan_num"],
        "pair_id": p2["pair_id"],
        "decoy_rank": p2["decoy_rank"],
        "orig_pep_id": p2["orig_pep_id"],
        "is_target": p2["decoy_rank"] == 0,
        "sequence": hit_seqs,
        "proteins": (lambda _ops, _drs: (lambda _cache: np.array(
            [_cache.setdefault((op, dr), database.protein_label(op, dr)) for op, dr in zip(_ops, _drs)], dtype=object
        ))({}))(p2["orig_pep_id"].tolist(), p2["decoy_rank"].tolist()),
        "charge": p2["charge"].astype(np.int32),
        "isotope_err": p2["isotope_err"].astype(np.int32),
        "missed": p2["missed"].astype(np.int32),
        "semi": p2["semi"].astype(np.int32),
        "n_mods": p2["n_mods"].astype(np.int32),
        "mod_pos0": p2["mod_pos0"].astype(np.int32),
        "mod_type0": p2["mod_type0"].astype(np.int32),
        "mod_pos1": p2["mod_pos1"].astype(np.int32),
        "mod_type1": p2["mod_type1"].astype(np.int32),
        "rt_min": p2["rt_min"].astype(np.float64),
        "exp_mz": p2["exp_mz"],
        "calc_mass": p2["calc_mass"],
        "pre_ppm": p2["pre_ppm"],
        "hyperscore": p2["hyperscore"],
        "poisson_ll": p2["poisson_ll"],
        "xcorr": p2["xcorr"],
        "xcorr_z": p2["xcorr_z"],
        "delta_xcorr": p2["delta_xcorr"],
        "nl_xcorr": p2["nl_xcorr"],
        "comb_score": comb_s,
        "delta_next": p2["delta_next"],
        "delta_poisson": p2["delta_poisson"],
        "matched_int_frac": p2["matched_int_frac"],
        "sqrt_cosine": p2["sqrt_cosine"],
        "series_cont": p2["series_cont"],
        "max_run": p2["max_run"],
        "n_b2": p2["n_b2"],
        "n_y2": p2["n_y2"],
        "frac_matched": frac_matched,
        "frag_rms_err": p2["frag_rms_err"],
        "frag_mass_ll": p2["frag_mass_ll"],
        "abs_pre_z": abs_pre_z,
        "ms1_iso_cos": ms1_cos,
        "ms1_log_int": ms1_log_i,
        "ms1_apex_dt": ms1_dt,
        "rt_z": rt_z_all[pick],
        "spec_z": spec_z,
        "log_cand_cnt": np.log1p(p2["spec_cand_count"]),
        "pep_len": np.fromiter((len(s) for s in uniq_seqs), dtype=np.float64, count=len(uniq_seqs))[sid_inv[pick]],
        "base_score": base_s,
        "score": base_s,
    })
    if run.has_mobility:
        frame["ion_mobility"], frame["mobility_z"] = seen_mob[pick], mob_z[pick]
    return frame, cv_gid_all[pick], rt_model, pick


def _unmix_run(
    run: Any, df: pd.DataFrame, cv_gid: np.ndarray, rt_model: OofRtModel, database: _DdaDatabase, cal: MassCalibration,
    cvar: list[tuple[int, str, float]], n_threads: int,
) -> tuple[pd.DataFrame, np.ndarray, Any | None, dict[str, Any], tuple[Any, np.ndarray, np.ndarray]]:
    """Add the further peptides of every spectrum and the agreement of all matches with the run's own spectrum model.

    Returns all matches (the first of every spectrum come first), their cross-validation families, the claimed peaks,
    diagnostics, and what the first matches taught: the spectrum models, which matches are confident, and how likely each is wrong."""
    score, hit, confident = confident_matches(df, cv_gid, _N_DECOYS_PER_TARGET, n_threads)
    tol = ext.FragmentTolerance(cal.frag_tol_ppm, cal.frag_tol_da, cal.frag_shift_ppm, cal.frag_shift_da)
    masses, mod_mass = database.residue_masses, database.mod_masses
    wrong = match_error(score, df["is_target"].to_numpy(dtype=bool), _N_DECOYS_PER_TARGET)
    train_hit = hit if hit.any() else (df["is_target"].to_numpy(dtype=bool) & (wrong < 0.5))
    models, fold = fit_spectrum_models(run, df, score, train_hit, cv_gid, mod_mass, masses, tol, n_threads)
    df[list(AGREEMENT_COLUMNS)] = models.agreement(run, match_table(df, mod_mass), fold, None, n_threads)
    df["co_isolated"] = False
    df["unclaimed_share"] = 1.0
    diag: dict[str, Any] = {"n_confident": int(hit.sum()), "n_queries": 0, "n_further_matches": 0, "spectrum_models": models.info()}
    unmixed = None
    found: list[tuple[pd.DataFrame, np.ndarray]] = []
    if confident.any():
        unmixed = ext.unmix_spectra(
            run, match_table(df[confident], mod_mass), masses, tol, cal.pre_shift_ppm, cal.pre_tol_ppm, database.phospho, n_threads,
        )
        diag["n_queries"] = len(unmixed)
        for hits in database.search_further(run, cal, unmixed):
            if len(hits["spec_idx"]) > 0:
                found.append(_dda_match_frame(hits, database, run, str(df["run_id"].iloc[0]), int(df["run_idx"].iloc[0]), rt_model, cal, cvar, n_threads)[:2])
        if found:
            more, more_gid = pd.concat([f for f, _ in found], ignore_index=True), np.concatenate([g for _, g in found])
            keep = drop_repeats(more, df)
            more, more_gid = more.iloc[keep].reset_index(drop=True), more_gid[keep]
            more[list(AGREEMENT_COLUMNS)] = models.agreement(run, match_table(more, mod_mass), model_folds(more_gid), unmixed, n_threads)
            more["co_isolated"] = True
            more["unclaimed_share"] = unmixed.left()[more["spec_idx"].to_numpy()].astype(np.float64)
            diag["n_further_matches"] = len(more)
            df, cv_gid = pd.concat([df, more], ignore_index=True), np.concatenate([cv_gid, more_gid])
    df[list(relatives.COLUMNS)] = relatives.weigh(run, df, model_folds(cv_gid), train_hit, models, cal, unmixed, mod_mass, _MASS_PROTON, n_threads)
    charge = df["charge"].to_numpy(dtype=np.int32)
    mono_mz = (df["calc_mass"].to_numpy(dtype=np.float64) / charge + _MASS_PROTON) * (1.0 + cal.pre_shift_ppm * 1e-6)
    df["precursor_share"] = ext.precursor_share(run, df["spec_idx"].to_numpy(dtype=np.int32), mono_mz, charge, cal.pre_tol_ppm, n_threads).astype(np.float64)
    return df, cv_gid, unmixed, diag, (models, hit, wrong)


def _place_dda_phosphates(
    run: Any, df: pd.DataFrame, cv_gid: np.ndarray, learned: tuple[Any, np.ndarray, np.ndarray], unmixed: Any | None, cal: MassCalibration, database: _DdaDatabase,
    ph_codes: np.ndarray, alanine: bool, requests: list[dict[str, Any]], n_threads: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Where the phosphates of the matches of one run sit. `requests` has one row per phospho-bearing match of `df`, in its order."""
    models, confident, wrong = learned
    code = df[["mod_type0", "mod_type1"]].to_numpy(dtype=np.int64)
    phospho = np.isin(code, ph_codes)
    rows = np.flatnonzero(phospho.any(axis=1))
    part, code, phospho, family = df.iloc[rows], code[rows], phospho[rows], cv_gid[rows]
    first = rows < confident.size           # a further peptide of a spectrum is placed on the peaks that the first one has not claimed
    sure, error = np.zeros(rows.size, dtype=bool), np.ones(rows.size)
    sure[first], error[first] = confident[rows[first]], wrong[rows[first]]
    pos = np.where((code > 0) & ~phospho, part[["mod_pos0", "mod_pos1"]].to_numpy(dtype=np.int64), -1).astype(np.int16)
    mass = database.mod_masses[np.where(phospho, 0, code)]
    k, fold = phospho.sum(axis=1).astype(np.int32), model_folds(family)
    sulfate = sulfate_share(part["pre_ppm"].to_numpy(dtype=np.float64), part["calc_mass"].to_numpy(dtype=np.float64), sure, cal.pre_tol_ppm)
    for row, s in zip(requests, sulfate.tolist()):
        row["sulfate_prob"] = s
    spec, sequence, charge = part["spec_idx"].to_numpy(), part["sequence"].to_numpy(dtype=object), part["charge"].to_numpy()

    def table(of: np.ndarray) -> Any:
        return ext.MatchTable(spec[of].tolist(), sequence[of].tolist(), charge[of].tolist(), pos[of], mass[of])

    own, further = np.flatnonzero(first), np.flatnonzero(~first)
    right = np.where(part["is_target"].to_numpy(dtype=bool), (1.0 - error) * (1.0 - sulfate), 0.0)
    survey, begin, end = ext.elution_peaks(run, spec, part["calc_mass"].to_numpy(dtype=np.float64), charge, cal.pre_shift_ppm, cal.pre_tol_ppm, n_threads)
    peak = elution_groups(peptide_forms(requests), survey, begin, end)
    site_model = learn_sites(run, models, table(own), k[own], fold[own], family[own], peak[own], right[own], n_threads)
    order = np.concatenate([own, further])
    parts = [(table(of), k[of], fold[of], claimed) for of, claimed in ((own, None), (further, unmixed)) if of.size]
    return place_phosphates(run, models, parts, peak[order], right[order], site_model, alanine, [requests[i] for i in order.tolist()], n_threads), site_model.info()


def _phospho_requests(
    df: pd.DataFrame, run_id: str, ph_codes: np.ndarray, cvar: list[tuple[int, str, float]], cstat: list[tuple[str, float]],
) -> list[dict[str, Any]]:
    """One localisation request per row of `df` (phospho-bearing matches only)."""
    ph_set = set(ph_codes.tolist())
    reqs = []
    for row in df.itertuples(index=False):
        fpos, fmass = [], []
        for mp, mt in ((row.mod_pos0, row.mod_type0), (row.mod_pos1, row.mod_type1)):
            if mt == 1:
                fpos.append(int(mp)); fmass.append(15.99491461957)
            elif mt >= 4 and int(mt) not in ph_set and (int(mt) - 4) < len(cvar):
                fpos.append(int(mp)); fmass.append(float(cvar[int(mt) - 4][2]))
        if row.sequence:
            for st_tgt, st_dm in cstat:
                low_st = st_tgt.lower()
                if low_st in ("n-term", "nterm", "^"):
                    fpos.append(0); fmass.append(float(st_dm))
                elif low_st in ("c-term", "cterm", "$"):
                    fpos.append(len(row.sequence) - 1); fmass.append(float(st_dm))
                else:
                    for ri_s, ch_s in enumerate(row.sequence):
                        if ch_s in st_tgt:
                            fpos.append(ri_s); fmass.append(float(st_dm))
        reqs.append({
            "run_id": run_id,
            "spec_idx": int(row.spec_idx),
            "scan_num": int(row.scan_num),
            "sequence": row.sequence,
            "proteins": row.proteins,
            "is_target": bool(row.is_target),
            "pair_id": int(row.pair_id),
            "decoy_rank": int(row.decoy_rank),
            "charge": int(row.charge),
            "k_phospho": int(int(row.mod_type0) in ph_set) + int(int(row.mod_type1) in ph_set),
            "fixed_var_pos": fpos,
            "fixed_var_mass": fmass,
            "base_score": float(row.base_score),
        })
    return reqs


def _dda_spectrum_and_peptide_q(psms: pd.DataFrame, n_decoys: int = _N_DECOYS_PER_TARGET) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute DDA spectrum-level and peptide-level Multi-Knockoff+ q-values with marginal semi, co_isolated, and relative stratification."""
    _dda_semi = psms["semi"].to_numpy(dtype=np.uint8) if "semi" in psms.columns else np.zeros(len(psms), dtype=np.uint8)
    _sc_dda = psms["score"].to_numpy(dtype=np.float64)
    _it_dda = psms["is_target"].to_numpy(dtype=bool)
    _rel_dda = psms["relative"].to_numpy(dtype=np.float64) if "relative" in psms.columns else None

    def _spec_q(sc: np.ndarray, it: np.ndarray, rl: np.ndarray | None) -> np.ndarray:
        q = _spectrum_level_mk_qvalues(sc, it, n_decoys)
        return relatives.with_relatives(q, sc, it, rl) if rl is not None else q

    def _pep_q_with_rel(sc: np.ndarray, it: np.ndarray, pid: np.ndarray, rl: np.ndarray | None) -> np.ndarray:
        q, won = multi_knockoff_qvalues(sc, it, pid, n_decoys)
        if rl is None or not bool(won.any()):
            return q
        # Only Multi-Knockoff+ pair winners enter relative-FDP accounting; non-winners remain pinned at q = 1.0!
        out = q.copy()
        w_idx = np.flatnonzero(won)
        out[w_idx] = relatives.with_relatives(q[w_idx], sc[w_idx], it[w_idx], rl[w_idx])
        return np.maximum(q, out)

    _sq_dda = _spec_q(_sc_dda, _it_dda, _rel_dda)
    if np.unique(_dda_semi).size > 1:
        for _sv in np.unique(_dda_semi).tolist():
            _ms = _dda_semi == _sv
            _sq_dda[_ms] = np.maximum(_sq_dda[_ms], _spec_q(_sc_dda[_ms], _it_dda[_ms], None if _rel_dda is None else _rel_dda[_ms]))
    if "co_isolated" in psms.columns:
        _dda_coiso = psms["co_isolated"].to_numpy(dtype=bool)
        if bool(_dda_coiso.any()) and not bool(_dda_coiso.all()):
            for _cv in (False, True):
                _mc = _dda_coiso == _cv
                _sq_dda[_mc] = np.maximum(_sq_dda[_mc], _spec_q(_sc_dda[_mc], _it_dda[_mc], None if _rel_dda is None else _rel_dda[_mc]))

    _pid_all = psms["pair_id"].to_numpy(dtype=np.int64)
    pep_entity = _pid_all * (n_decoys + 1) + psms["decoy_rank"].to_numpy(dtype=np.int64)
    pep_q, pep_best_m = collapse_and_fdr(_sc_dda, _it_dda, _pid_all, pep_entity, n_decoys)
    if pep_best_m.any():
        _b_idx = np.flatnonzero(pep_best_m)
        _b_ent = pep_entity[_b_idx]
        _e_ord = np.argsort(_b_ent, kind="stable")
        _b_idx = _b_idx[_e_ord]
        _e_s = _b_ent[_e_ord]
        _b_sc = _sc_dda[_b_idx]
        _b_ist = _it_dda[_b_idx]
        _b_pid = _pid_all[_b_idx]
        _b_rel = None if _rel_dda is None else _rel_dda[_b_idx]

        _pq_b = _pep_q_with_rel(_b_sc, _b_ist, _b_pid, _b_rel)
        if np.unique(_dda_semi).size > 1:
            _b_semi = _dda_semi[_b_idx]
            for _sv in np.unique(_b_semi).tolist():
                _ms = _b_semi == _sv
                if bool(_ms.any()):
                    _pq_b[_ms] = np.maximum(_pq_b[_ms], _pep_q_with_rel(_b_sc[_ms], _b_ist[_ms], _b_pid[_ms], None if _b_rel is None else _b_rel[_ms]))
        if "co_isolated" in psms.columns:
            _b_co = psms["co_isolated"].to_numpy(dtype=bool)[_b_idx]
            if bool(_b_co.any()) and not bool(_b_co.all()):
                _ord_p = np.lexsort((-_b_sc, _b_pid))
                _p_s = _b_pid[_ord_p]
                _first_p = np.concatenate(([True], _p_s[1:] != _p_s[:-1]))
                _u_pid = _p_s[_first_p]
                _u_co = _b_co[_ord_p[_first_p]].astype(np.int8)
                _pair_co = _u_co[np.searchsorted(_u_pid, _b_pid)]
                if np.unique(_pair_co).size > 1:
                    for _cv in np.unique(_pair_co).tolist():
                        _mc = _pair_co == _cv
                        if bool(_mc.any()):
                            _pq_b[_mc] = np.maximum(_pq_b[_mc], _pep_q_with_rel(_b_sc[_mc], _b_ist[_mc], _b_pid[_mc], None if _b_rel is None else _b_rel[_mc]))
        pep_q = _pq_b[np.searchsorted(_e_s, pep_entity)]
    return _sq_dda, pep_q, pep_best_m, pep_entity


def _search_dda_pipeline(
    paths: list[Path],
    fasta_path: Path,
    ox_m: bool,
    phos: bool,
    pala: bool,
    carbam: bool,
    fdr: float,
    flr: float,
    n_threads: int,
    design: pd.DataFrame | None,
    at_hand: list[Any] | None = None,         # the first run, if it has been read already: who takes it out of the list is alone in holding it
    custom_var_mods: list[tuple[int, str, float]] | None = None,
    custom_static_mods: list[tuple[str, float]] | None = None,
    tmt_kit: str | None = None,
    enzyme: str = "trypsin",
    impurities: dict[str, dict[tuple[int, int], float]] | None = None,
    decoy_seed: int = 0,
) -> CupellaResult:
    t0 = time.perf_counter()
    names, seqs = read_fasta(fasta_path)
    # Single uniform digestion rule: tryptic digest (7..35 aa, <=2 missed cleavages) plus intact
    # admission of any FASTA entry <= 35 aa (deduplicated per shard in chemistry.hpp).
    cvar = list(custom_var_mods or ())
    cstat = list(custom_static_mods or ())
    enz = _parse_enzyme(enzyme)
    enz_name, enz_code = enz[0], enz[1]
    database = _DdaDatabase(names, seqs, enz, ox_m, phos, pala, carbam, cvar, cstat, n_threads, decoy_seed=decoy_seed)
    t_db = time.perf_counter() - t0

    dda_runs: list[dict[str, Any]] = []
    _ph_codes = _phospho_mod_codes(cvar)
    localize = phos or len(set(_ph_codes.tolist())) > 2

    for r_i, p in enumerate(paths):
        run_id = p.stem
        tr0 = time.perf_counter()
        run = at_hand.pop() if r_i == 0 and at_hand else _load_run(p, n_threads)
        meta = run.metadata()
        run_fp, _ = _run_content_fingerprint(run, meta)
        is_hr, p5_sp = detect_ms2_resolution(run, meta)
        if run.has_mobility:
            run = sliced(ext, run, False, n_threads)
            meta = run.metadata()
        # Wide exploratory calibration on up to 2500 evenly spaced MS2 spectra, then the calibrated narrow search
        # with full isotope error [-1, 2] and the top five distinct sequences for out-of-fold RT re-ranking.
        p2, cal = database.search(run, is_hr, p5_sp)
        elapsed_r = time.perf_counter() - tr0
        cal_entry = {
            "is_high_res_ms2": cal.is_high_res_ms2,
            "ms2_p5_spacing_da": round(cal.ms2_p5_spacing_da, 5),
            "pre_shift_ppm": round(cal.pre_shift_ppm, 3),
            "pre_sigma_ppm": round(cal.pre_sigma_ppm, 3),
            "pre_tol_ppm": round(cal.pre_tol_ppm, 3),
            "frag_tol_ppm": round(cal.frag_tol_ppm, 3),
            "frag_tol_da": round(cal.frag_tol_da, 5),
            "frag_sigma_da": round(cal.frag_sigma_da, 5),
            "iso_log_prior": [round(float(v), 3) for v in cal.iso_log_prior],
            "n_anchors": int(cal.n_anchors),
            "n_spectra": int(run.n_spectra),
            "n_ms2": int((meta["ms_level"] == 2).sum()),
            "wall_s": round(elapsed_r, 3),
        }
        meta_entry = {
            "run_id": run_id,
            "file": p.name,
            "mode": "dda",
            "n_spectra": int(run.n_spectra),
            "ms1_ppm_mad": float(cal.pre_sigma_ppm),
            "ms2_ppm_mad": float(cal.frag_sigma_ppm if cal.is_high_res_ms2 else cal.frag_sigma_da * 1000.0),
            "is_high_res_ms2": bool(cal.is_high_res_ms2),
            "n_linked_ms3_scans": int(np.sum(np.asarray(meta["parent_spec_idx"]) >= 0)),
        }

        if len(p2["spec_idx"]) == 0:
            dda_runs.append({
                "fp": run_fp, "name": p.name, "path_str": str(p), "run_id": run_id,
                "df": None, "cv_gid": None, "meta": meta_entry, "cal": cal_entry, "ptm": [],
            })
            continue
        rt_range = (float(np.min(meta["rt_min"])), float(np.max(meta["rt_min"]))) if meta["rt_min"].size else (0.0, 1.0)
        df_r, cv_gid_r, rt_model, _ = _dda_match_frame(p2, database, run, run_id, r_i, rt_range, cal, cvar, n_threads)
        del p2
        cal_entry["rt_sigma_min"] = round(float(rt_model.sigma), 4)
        cal_entry["rt_model_valid"] = rt_model.valid
        df_r, cv_gid_r, unmixed, cal_entry["unmixing"], learned = _unmix_run(run, df_r, cv_gid_r, rt_model, database, cal, cvar, n_threads)
        further = df_r["co_isolated"].to_numpy(dtype=bool) if "co_isolated" in df_r else np.zeros(len(df_r), dtype=bool)
        survey, sure = Survey(run, cal.pre_shift_ppm, cal.pre_tol_ppm, n_threads), df_r.iloc[np.flatnonzero(learned[1])]
        survey.learn(_selected(sure, meta), sure["rt_min"].to_numpy(dtype=np.float64))
        selected = _selected(df_r, meta)
        df_r["mobility_lane"] = selected.voltage
        df_r["precursor_min"], df_r["precursor_amount"], df_r["precursor_ppm"] = survey.at(selected, df_r["rt_min"].to_numpy(dtype=np.float64))
        cal_entry["survey_shift_ppm"], cal_entry["survey_tol_ppm"], cal_entry["elution_sigma_min"] = round(survey.shift, 3), round(survey.tol, 3), round(survey.width, 5)

        labels = None
        if tmt_kit is not None:
            _tag_mass, _tmt_chs = _TMT_KITS[tmt_kit]
            _shift_tmt = float(cal.frag_shift_ppm) if cal.is_high_res_ms2 else 0.0
            _tmt_mzs = np.asarray([mz_c * (1.0 + _shift_tmt * 1e-6) for _, mz_c in _tmt_chs], dtype=np.float64)
            _rep_tol = min(20.0, float(cal.frag_tol_ppm)) if cal.is_high_res_ms2 else 20.0
            _rep_mat = np.asarray(
                ext.extract_tmt_reporters_cpp(run, df_r["spec_idx"].to_numpy(dtype=np.int32), _tmt_mzs, _rep_tol, 0.0025, n_threads),
                dtype=np.float64,
            )
            # The reporter ions of a spectrum are counted once, for the peptide the instrument selected.
            _rep_mat[further] = 0.0
            labels = read_signals(run, meta, df_r, _rep_mat, _tmt_chs, _tag_mass, cal, n_threads)

        raw_r: list[dict[str, Any]] = []
        if localize:
            m_phos = np.isin(df_r["mod_type0"].to_numpy(), _ph_codes) | np.isin(df_r["mod_type1"].to_numpy(), _ph_codes)
            reqs = _phospho_requests(df_r.iloc[np.flatnonzero(m_phos)], run_id, _ph_codes, cvar, cstat)
            if reqs:
                raw_r, cal_entry["sites"] = _place_dda_phosphates(run, df_r, cv_gid_r, learned, unmixed, cal, database, _ph_codes, pala, reqs, n_threads)
        dda_runs.append({
            "fp": run_fp, "name": p.name, "path_str": str(p), "run_id": run_id,
            "df": df_r, "cv_gid": cv_gid_r, "meta": meta_entry, "cal": cal_entry, "ptm": raw_r, "labels": labels,
            "survey": (survey.shift, survey.tol, survey.width, survey.cycle),
        })
        del survey, run

    # No later stage opens a digest. Keep only hit-to-protein membership.
    database._partitions = None
    database._pair_ids.parts.clear()
    database._peptide_ids.parts.clear()
    database._op_sizes.clear()
    database._op_proteins.clear()

    # Order runs strictly by spectrum-content fingerprint (filename only breaks byte-identical ties)
    dda_runs.sort(key=lambda r: (r["fp"], r["name"], r["path_str"]))
    all_hits_frames: list[pd.DataFrame] = []
    cv_gid_parts: list[np.ndarray] = []
    run_meta_rows: list[dict[str, Any]] = []
    ptm_rows_all: list[dict[str, Any]] = []
    cal_diags: dict[str, Any] = {}
    run_ids: list[str] = []
    for canon_ri, rec_r in enumerate(dda_runs):
        rid = rec_r["run_id"]
        run_ids.append(rid)
        run_meta_rows.append(rec_r["meta"])
        cal_diags[rid] = rec_r["cal"]
        df_r = rec_r["df"]
        if df_r is not None:
            df_r["run_idx"] = np.int32(canon_ri)
            all_hits_frames.append(df_r)
            cv_gid_parts.append(rec_r["cv_gid"])
        if rec_r["ptm"]:
            canon_tag = f"{canon_ri:08d}"
            for pr in rec_r["ptm"]:
                pr["row"]["_orig_run_id"] = rid
                pr["row"]["_canon_ri"] = canon_ri
                pr["row"]["run_id"] = canon_tag
            ptm_rows_all.extend(rec_r["ptm"])

    if not all_hits_frames:
        return _empty_result("dda", run_meta_rows, {"calibration": cal_diags, "db_build_s": round(t_db, 3)}, design=design)

    psms = pd.concat(all_hits_frames, ignore_index=True)
    X_feat, weights = evidence_matrix(psms), psms[list(relatives.COLUMNS)].to_numpy()
    psms = psms.drop(columns=[c for c in (*_WORKING_COLUMNS, *relatives.COLUMNS) if c in psms])
    # Group ID for CV: canonical I/L target sequence hash (target & all paired decoys share the same fold as RT!)
    cv_gid_cat = np.concatenate(cv_gid_parts) if len(cv_gid_parts) > 1 else cv_gid_parts[0]
    rescored, res_diag = group_cv_rescore(
        X_feat,
        psms["base_score"].to_numpy(dtype=np.float64),
        psms["is_target"].to_numpy(dtype=bool),
        psms["pair_id"].to_numpy(dtype=np.int64),
        _N_DECOYS_PER_TARGET,
        n_folds=3,
        cv_group_ids=cv_gid_cat,
        n_threads=n_threads,
    )
    own_score, _pep_of_row, _it_dda = np.asarray(rescored, dtype=np.float64), psms["orig_pep_id"].to_numpy(dtype=np.int64), psms["is_target"].to_numpy(dtype=bool)
    # A relative that differs in a residue or two is another way to be wrong, which decoys do not show.
    sure = _it_dda & (_spectrum_level_mk_qvalues(own_score, _it_dda, _N_DECOYS_PER_TARGET) <= 0.01)
    doubt = relatives.doubts(weights, sure, psms["run_idx"].to_numpy(), len(run_ids), alone=own_score)
    for rid, info in zip(run_ids, doubt.info):
        cal_diags[rid]["relatives"] = info
    alone, own_score = own_score, doubt.lower(own_score)
    odds = MatchOdds(own_score, _it_dda, _pep_of_row, database.search_space(), _N_DECOYS_PER_TARGET, False, n_threads)
    res_diag["protein_prior"] = {"experiment": odds.info}
    psms["own_score"], psms["score"] = own_score, doubt.lower(odds(alone, _pep_of_row))
    psms["relative"], psms["deamidated"] = doubt.relative, doubt.deamidated
    _sq_dda, pep_q, pep_best_m, pep_entity = _dda_spectrum_and_peptide_q(psms, _N_DECOYS_PER_TARGET)
    psms["spectrum_q"] = _sq_dda
    psms["peptide_q"] = pep_q
    peptides = psms[pep_best_m].drop(columns=["mobility_lane"], errors="ignore").sort_values(["peptide_q", "score"], ascending=[True, False])
    best_match = peptides.index.to_numpy()
    peptides = peptides.reset_index(drop=True)

    # Protein-group level picked Multi-Knockoff+ FDR, on what the peptides show by themselves: their prior came from the proteins.
    alone = np.flatnonzero(collapse_and_fdr(own_score, _it_dda, psms["pair_id"].to_numpy(dtype=np.int64), pep_entity, _N_DECOYS_PER_TARGET)[1])
    groups = infer_protein_groups(
        own_score[alone], psms["decoy_rank"].to_numpy(dtype=np.int32)[alone], _pep_of_row[alone].astype(np.int32),
        database.pep_offsets, database.pep_proteins, database.protein_names, _N_DECOYS_PER_TARGET, n_threads, pep_il_seqs=database.target_il_map(_pep_of_row[alone]),
    )
    proteins = groups.table
    member = psms["orig_pep_id"].to_numpy(dtype=np.int64), psms["decoy_rank"].to_numpy(dtype=np.int64)
    psms["protein_group"] = groups.name_of(*member, psms["proteins"])
    psms["protein_q"] = groups.q_of(*member)
    psms["run_protein_q"] = _dda_run_protein_q(psms, len(run_ids), database, n_threads, cohort_groups=groups) if len(run_ids) > 1 else psms["protein_q"]

    # MaxLFQ protein quantification from MS1 precursor log-intensity across runs. A protein group needs the experiment
    # and the run itself behind it: a value in a run rests on evidence of that run.
    label_diag: dict[str, Any] = {}
    label_errors: pd.DataFrame | None = None
    if tmt_kit is not None:
        signals = {ri: rec["labels"] for ri, rec in enumerate(dda_runs) if rec["df"] is not None}
        prot_mat, cnt_mat, label_errors, label_diag = _quantify_labels(psms, signals, run_ids, fdr, tmt_kit, impurities)
        for column in [c for c in psms if c.startswith("tmt_")]:
            peptides[column] = psms[column].to_numpy()[best_match]
        norm_shifts = {rid: 0.0 for rid in run_ids}
        precursors = None
    else:
        precursors, attested, runs_diag = _precursors_by_run(psms, cv_gid_cat, dda_runs, fdr, n_threads)
        prot_mat, cnt_mat, norm_shifts = _quantify_dda_proteins(precursors, attested, run_ids)
        precursors = precursors.drop(columns=["group", "precursor"])
    psms = psms.drop(columns="mobility_lane")

    run_obs = pd.DataFrame(run_meta_rows).set_index("run_id")
    run_obs["norm_shift_log2"] = run_obs.index.map(lambda r: norm_shifts.get(r, 0.0))
    _attach_design(run_obs, design)

    # Finalize PTM localization strictly post-FDR using canonical run tags for rename-invariant tie-breaking
    if ptm_rows_all:
        # Fu & Qian (2014) subgroup Multi-Knockoff+ FDR on phospho-bearing PSMs so large
        # unmodified pools cannot subsidize false phospho calls into 1% FLR.
        _ph_codes_all = _phospho_mod_codes(cvar)
        _ph_m = np.isin(psms["mod_type0"].to_numpy(), _ph_codes_all) | np.isin(psms["mod_type1"].to_numpy(), _ph_codes_all)
        _ph_df = psms[_ph_m]
        _q_sub = _spectrum_level_mk_qvalues(
            _ph_df["score"].to_numpy(dtype=np.float64),
            _ph_df["is_target"].to_numpy(dtype=bool),
            _N_DECOYS_PER_TARGET,
        )
        _q_eff = np.maximum(_ph_df["spectrum_q"].to_numpy(dtype=np.float64), _q_sub)
        _wrong = np.maximum(
            match_error(psms["score"].to_numpy(dtype=np.float64), psms["is_target"].to_numpy(dtype=bool), _N_DECOYS_PER_TARGET)[_ph_m],
            match_error(_ph_df["score"].to_numpy(dtype=np.float64), _ph_df["is_target"].to_numpy(dtype=bool), _N_DECOYS_PER_TARGET),
        )
        key_q = dict(zip(
            zip(_ph_df["run_idx"].tolist(), _ph_df["spec_idx"].tolist(), _ph_df["pair_id"].tolist()),
            zip(_q_eff.tolist(), _ph_df["score"].tolist(), _wrong.tolist()),
        ))
        for rec in ptm_rows_all:
            row = rec["row"]
            row["spectrum_q"], row["score"], row["match_error"] = key_q.get((row["_canon_ri"], row["spec_idx"], row["pair_id"]), (1.0, 0.0, 1.0))
        loc_rows = finalize_phospho_localization(ptm_rows_all, fdr=fdr, flr=flr)
        for lr_row in loc_rows:
            orig_rid = lr_row.pop("_orig_run_id", None)
            lr_row.pop("_canon_ri", None)
            if orig_rid is not None:
                lr_row["run_id"] = orig_rid
        ptm_df = pd.DataFrame(loc_rows)
    else:
        ptm_df = pd.DataFrame(columns=_EMPTY_PTM_COLS)

    nan_cnt = int(np.isnan(psms["score"].to_numpy()).sum() + np.isnan(psms["spectrum_q"].to_numpy()).sum())
    diag = {
        "mode": "dda",
        "enzyme": enz_name,
        "tryptic_digest": bool(enz_code == 0),
        "n_decoys_per_target": _N_DECOYS_PER_TARGET,
        "n_target_pairs": int(database.n_pairs),
        "n_peptidoforms": int(database.n_peptidoforms),
        "db_build_s": round(t_db, 3),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "calibration": cal_diags,
        "rescoring": res_diag,
        "converged": bool(res_diag.get("converged", True)),
        "nan_count": nan_cnt,
        "inf_count": int(np.isinf(psms["score"].to_numpy()).sum() + np.isinf(psms["spectrum_q"].to_numpy()).sum()),
        "cap_hit": not bool(res_diag.get("converged", True)),
        "fdr_target": float(fdr),
        "flr_target": float(flr),
    }
    if tmt_kit is not None:
        diag["labels"] = label_diag
    else:
        diag["across_runs"] = runs_diag
    return CupellaResult(
        mode="dda", psms=psms, peptides=peptides, proteins=proteins,
        ptm_sites=ptm_df, protein_matrix=prot_mat, precursor_counts=cnt_mat,
        run_metadata=run_obs, diagnostics=diag, protein_errors=label_errors, precursors=precursors,
    )


def _dda_run_protein_q(
    psms: pd.DataFrame, n_runs: int, database: _DdaDatabase, n_threads: int, cohort_groups: Any | None = None
) -> np.ndarray:
    """Protein-group q-value of every match from the evidence of its own run alone (one competition per run)."""
    m = _N_DECOYS_PER_TARGET
    run = psms["run_idx"].to_numpy(dtype=np.int64)
    score, is_t = psms["own_score"].to_numpy(dtype=np.float64), psms["is_target"].to_numpy(dtype=bool)
    pair, rank = psms["pair_id"].to_numpy(dtype=np.int64), psms["decoy_rank"].to_numpy(dtype=np.int32)
    peptide = psms["orig_pep_id"].to_numpy(dtype=np.int32)
    out = np.ones(len(psms), dtype=np.float64)
    for r in range(n_runs):
        k = np.flatnonzero(run == r)
        if k.size == 0:
            continue
        _, best = collapse_and_fdr(score[k], is_t[k], pair[k], pair[k] * (m + 1) + rank[k], m)
        b = k[best]
        groups = infer_protein_groups(score[b], rank[b], peptide[b], database.pep_offsets, database.pep_proteins, database.protein_names, m, n_threads, pep_il_seqs=database.target_il_map(peptide[b]))
        out[k] = groups.attested_q_of(peptide[k], rank[k], cohort_groups) if cohort_groups is not None else groups.q_of(peptide[k], rank[k])
    return out


def _quantify_labels(
    psms: pd.DataFrame, signals: dict[int, Any], run_ids: list[str], fdr: float, kit: str, impurities: dict[str, dict[tuple[int, int], float]] | None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Proteins x channels of every run: log2 amounts, matches with a reporter ion there, and standard errors of the log2 amounts.

    `psms` gets the reporter signals freed of neighbouring channels, and the share of them that co-isolated peptides gave."""
    tag_mass, channels = _TMT_KITS[kit]
    names = [name for name, _ in channels]
    confident = (psms["is_target"] & (psms["spectrum_q"] <= fdr) & (psms["protein_q"] <= fdr) & (psms["run_protein_q"] <= fdr)).to_numpy(dtype=bool)
    group, group_names = pd.factorize(psms["protein_group"].astype(str))
    precursor = psms.groupby(["orig_pep_id", "charge", "mod_type0", "mod_pos0", "mod_type1", "mod_pos1"], sort=False).ngroup().to_numpy(dtype=np.int64)
    run = psms["run_idx"].to_numpy(dtype=np.int64)
    reporter, foreign = np.zeros((len(psms), len(names))), np.full(len(psms), np.nan)
    tables: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    diag: dict[str, Any] = {}
    for ri, rid in enumerate(run_ids):
        columns = names if len(run_ids) == 1 else [f"{rid}__{name}" for name in names]
        rows = np.flatnonzero(run == ri)
        empty = pd.DataFrame(index=pd.Index([], dtype=object), columns=columns, dtype=np.float64)
        if rows.size == 0:
            tables.append((empty, empty, empty))
            continue
        found = quantify_labels(signals[ri], confident[rows], group[rows], precursor[rows], channels, tag_mass, impurities)
        reporter[rows], foreign[rows] = found.reporter, found.foreign
        diag[rid] = found.info
        some = rows[confident[rows]]
        seen = np.zeros((group_names.size, len(names)))
        np.add.at(seen, group[some], signals[ri].reporter[confident[rows]] > 0.0)
        seen = seen[found.protein]
        with np.errstate(divide="ignore", invalid="ignore"):
            level = np.where((seen > 0) & (found.amount > 0.0), np.log2(found.amount), np.nan)
            error = np.where(np.isfinite(level), found.error, np.nan)
        index = pd.Index(group_names[found.protein], dtype=object)
        tables.append(tuple(pd.DataFrame(x, index=index, columns=columns) for x in (level, seen.astype(np.int64), error)))      # type: ignore[arg-type]
    for i, name in enumerate(names):
        psms[f"tmt_{name}"] = reporter[:, i]
    psms["tmt_foreign_share"] = foreign
    all_groups = pd.Index(np.unique(group_names[group[confident]].astype(str)) if confident.any() else [], dtype=object)
    amounts, counts, errors = (pd.concat(t, axis=1).reindex(all_groups) for t in zip(*tables))
    counts = counts.fillna(0).astype(np.int64)
    for t in (amounts, counts, errors):
        t.index.name = "protein_group"
    if len(amounts) > 0:
        amounts, shifts = delayed_normalize_runs(amounts)
        for ri, rid in enumerate(run_ids):
            if rid in diag:
                diag[rid]["channel_shift_log2"] = {name: round(float(shifts.get(name if len(run_ids) == 1 else f"{rid}__{name}", 0.0)), 4) for name in names}
    return amounts, counts, errors, diag


def _selected(matches: pd.DataFrame, meta: dict[str, Any]) -> Precursors:
    """The precursors of matches, at the ion mobility voltage (or slice of mobility) of their spectra."""
    charge, voltage = matches["charge"].to_numpy(dtype=np.int32), np.asarray(meta["faims_cv"], dtype=np.float32)
    at = voltage[matches["spec_idx"].to_numpy(dtype=np.int64)] if voltage.size else np.full(charge.size, np.nan, dtype=np.float32)
    return Precursors(matches["calc_mass"].to_numpy(dtype=np.float64) / charge + _MASS_PROTON, charge, at)


def _precursors_by_run(psms: pd.DataFrame, family: np.ndarray, runs: list[dict[str, Any]], fdr: float, n_threads: int) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Every precursor in every run in which a spectrum has identified it or, known from other runs, it was found in the survey scans.

    Returns the table, which protein groups (by their number in the column `group`) each run attests, and diagnostics."""
    sure = np.flatnonzero((psms["is_target"] & (psms["spectrum_q"] <= fdr)).to_numpy(dtype=bool))
    matches = psms.iloc[sure]
    of = matches.groupby(["orig_pep_id", "charge", "mod_type0", "mod_pos0", "mod_type1", "mod_pos1"], sort=False).ngroup().to_numpy(dtype=np.int64)
    run, amount = matches["run_idx"].to_numpy(dtype=np.int64), matches["precursor_amount"].to_numpy(dtype=np.float64)
    n, n_runs = int(of.max(initial=-1)) + 1, len(runs)
    # Of several matches in a run the best one counts that shows an amount, if any does.
    order = np.lexsort((-matches["score"].to_numpy(dtype=np.float64), amount <= 0.0, run, of))
    best = order[np.flatnonzero(np.diff(of[order] * n_runs + run[order], prepend=-1))]
    own, minute, error = np.zeros((n, n_runs), dtype=bool), np.full((n, n_runs), np.nan), np.full((n, n_runs), np.nan)
    cell = of[best], run[best]
    own[cell] = True
    traced = amount[best] > 0.0
    minute[cell] = np.where(traced, matches["precursor_min"].to_numpy(dtype=np.float64)[best], np.nan)
    error[cell] = np.where(traced, matches["precursor_ppm"].to_numpy(dtype=np.float64)[best], np.nan)
    group, _ = pd.factorize(psms["protein_group"].astype(str))
    n_groups = int(group.max(initial=-1)) + 1
    attested = np.zeros((n_groups, n_runs), dtype=bool)
    in_run = np.flatnonzero((psms["is_target"] & (psms["protein_q"] <= fdr) & (psms["run_protein_q"] <= fdr)).to_numpy(dtype=bool))
    attested[group[in_run], psms["run_idx"].to_numpy(dtype=np.int64)[in_run]] = True
    first = best[np.flatnonzero(np.diff(of[best], prepend=-1))]          # one match of every precursor
    known, its_group = matches.iloc[first], group[sure[first]]
    in_experiment, group_passes = (known[c].to_numpy(dtype=np.float64) <= fdr for c in ("peptide_q", "protein_q"))

    named = ["protein_group", "proteins", "sequence", "charge", "n_mods", "mod_pos0", "mod_type0", "mod_pos1", "mod_type1", "calc_mass", "peptide_q", "protein_q"]
    def rows(which: np.ndarray, r: np.ndarray, at: np.ndarray, much: np.ndarray, q: np.ndarray, by_spectrum: bool) -> pd.DataFrame:
        part = known[named].iloc[which].reset_index(drop=True)
        part.insert(0, "run_id", np.array([rec["run_id"] for rec in runs], dtype=object)[r])
        return part.assign(run_idx=r, precursor=which, group=its_group[which], minute=at, amount=much, q=q, by_spectrum=by_spectrum)

    parts = [rows(of[best], run[best], matches["precursor_min"].to_numpy(dtype=np.float64)[best], amount[best], matches["spectrum_q"].to_numpy(dtype=np.float64)[best], True)]
    diag: dict[str, Any] = {}
    if n_runs > 1 and n:
        own &= in_experiment[:, None]                       # only what the whole experiment vouches for is looked for elsewhere
        known_in = [np.flatnonzero(own[:, r] & np.isfinite(minute[:, r])) for r in range(n_runs)]
        table = Minutes(n, [(k, minute[k, r], np.ones(k.size)) for r, k in enumerate(known_in)])
        ends = [(float(rec["df"]["rt_min"].min()), float(rec["df"]["rt_min"].max())) if (rec["df"] is not None and len(rec["df"]) > 0) else (0.0, 1.0) for rec in runs]
        table.align([np.zeros(k.size) for k in known_in], lambda x, y, r: _fit_smooth_monotone_curve(x, y, *ends[r]), [rec["survey"][3] / math.sqrt(12.0) if "survey" in rec else 1.0 for rec in runs])
        which = Precursors(known["calc_mass"].to_numpy(dtype=np.float64) / known["charge"].to_numpy() + _MASS_PROTON, known["charge"].to_numpy(dtype=np.int32), known["mobility_lane"].to_numpy(dtype=np.float32))
        folds = assign_group_folds(family[sure[first]], n_folds=3)
        for r, rec in enumerate(runs):
            if "survey" not in rec or not table.clocks[r]:
                continue
            shift, tol, width, _ = rec["survey"]
            run_r = _load_run(Path(rec["path_str"]), n_threads)
            if run_r.has_mobility:
                run_r = sliced(ext, run_r, False, n_threads)
            found = look_for_missing(r, table, Survey(run_r, shift, tol, n_threads, width), which, own, minute[:, r], error, folds, fdr, n_threads)
            del run_r
            if found is None:
                continue
            attested[:, r] |= groups_seen(found.score, np.where(group_passes & ~attested[its_group, r], its_group, -1), n_groups, fdr)
            parts.append(rows(found.precursor, np.full(found.precursor.size, r), found.minute, found.amount, found.q, False))
            diag[rec["run_id"]] = {"by_spectrum": int(own[:, r].sum()), "found": int(found.precursor.size)}
        diag.update(table.info)
    out = pd.concat(parts, ignore_index=True).sort_values(["precursor", "run_idx"], kind="stable", ignore_index=True)
    return out, attested, diag


def _quantify_dda_proteins(precursors: pd.DataFrame, attested: np.ndarray, run_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """MaxLFQ amounts of protein groups from their precursors, in the runs that attest them; and from how many precursors."""
    group, run, amount = (precursors[c].to_numpy() for c in ("group", "run_idx", "amount"))
    k = np.flatnonzero((amount > 0.0) & attested[group, run])
    names = precursors["protein_group"].to_numpy(dtype=object)
    level, count = {}, {}
    for rows in np.split(k[np.argsort(group[k], kind="stable")], np.flatnonzero(np.diff(np.sort(group[k]))) + 1) if k.size else []:
        _, row = np.unique(precursors["precursor"].to_numpy()[rows], return_inverse=True)
        table = np.full((int(row.max()) + 1, len(run_ids)), np.nan)
        table[row, run[rows]] = np.log2(amount[rows])
        level[names[rows[0]]], count[names[rows[0]]] = maxlfq_rollup(table), np.isfinite(table).sum(axis=0).astype(np.int32)
    matrix, counts = (pd.DataFrame.from_dict(x, orient="index", columns=run_ids).rename_axis("protein_group").sort_index() for x in (level, count))
    matrix, shifts = delayed_normalize_runs(matrix)
    return matrix, counts, shifts


def _fit_smooth_monotone_curve(xa: np.ndarray, ya: np.ndarray, rt_min: float, rt_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Huber-reweighted, Gaussian-kernel-smoothed monotone curve with nonnegative tail extrapolation."""
    ux, inv = np.unique(xa, return_inverse=True)
    if ux.size < 6:
        mv = float(np.median(ya))
        return np.array([float(xa[0]), float(xa[-1])]), np.array([mv, mv])
    cnt = np.bincount(inv).astype(np.float64)
    uy = np.bincount(inv, weights=ya) / np.maximum(1.0, cnt)
    res = isotonic_regression(uy, weights=cnt, increasing=True)
    resid = ya - np.interp(xa, ux, res.x)
    sig0 = max(0.2, 1.4826 * float(np.median(np.abs(resid))))
    w = np.minimum(1.0, 1.5 * sig0 / np.maximum(np.abs(resid), 1e-6))
    uw = np.bincount(inv, weights=w)
    uy2 = np.bincount(inv, weights=ya * w) / np.maximum(1e-12, uw)
    res2 = isotonic_regression(uy2, weights=uw, increasing=True)
    xlo, xhi = float(ux[0]), float(ux[-1])
    xspan = max(1e-6, xhi - xlo)
    n_grid = 256
    gx = np.linspace(xlo, xhi, n_grid)
    gy = np.interp(gx, ux, res2.x)
    bw = max(0.015 * xspan, 0.5 * xspan / np.sqrt(max(16.0, float(xa.size))))
    dx = xspan / (n_grid - 1)
    kr = max(1, min(64, int(np.ceil(3.0 * bw / dx))))
    kd = np.arange(-kr, kr + 1, dtype=np.float64) * dx
    kern = np.exp(-0.5 * (kd / bw) ** 2)
    kern /= kern.sum()
    gy_sm = np.convolve(np.pad(gy, kr, mode="edge"), kern, mode="valid")
    k_edge = max(4, n_grid // 12)
    s_lo = max(0.0, float((gy_sm[k_edge] - gy_sm[0]) / max(1e-6, gx[k_edge] - gx[0])))
    s_hi = max(0.0, float((gy_sm[-1] - gy_sm[-1 - k_edge]) / max(1e-6, gx[-1] - gx[-1 - k_edge])))
    pad_x = 0.5 * xspan
    xk = np.concatenate(([xlo - pad_x], gx, [xhi + pad_x]))
    yk = np.concatenate(([max(rt_min, gy_sm[0] - s_lo * pad_x)], gy_sm, [min(rt_max, gy_sm[-1] + s_hi * pad_x)]))
    yk = np.maximum.accumulate(yk)
    return xk, yk


def _mobility_arguments(model: MobilityModel | None, window: tuple[np.ndarray, np.ndarray] | None, n: int) -> tuple[Any, Any, float, float]:
    """Mobility windows of all library entries for the C++ core; everything, as long as the model knows nothing."""
    if model is None:
        return None, None, 0.0, 0.0
    lo, hi = window if window is not None else (np.zeros(n, dtype=np.float32), np.full(n, np.inf, dtype=np.float32))
    return lo, hi, model.scatter, model.slice


def _side_by_side(*parts: np.ndarray | None) -> np.ndarray | None:
    there = [p for p in parts if p is not None]
    return None if not there else np.hstack(there)


@dataclass
class _DiaRTModel:
    """Monotone iRT alignment plus optional permutation-invariant Huber-Ridge AA-composition residual."""
    base: MonotoneRTModel
    mu_s: np.ndarray | None = None
    inv_sd_s: np.ndarray | None = None
    beta: np.ndarray | None = None
    bias: float = 0.0
    sigma_rt: float = 10.0
    valid: bool = False
    tail_half_min: float = 0.0

    def predict_pairs(
        self, pair_irt: np.ndarray, pair_feats: np.ndarray | ext.DiaRtRows | None = None,
        n_threads: int = 1, indices: np.ndarray | None = None,
    ) -> np.ndarray:
        if indices is not None and isinstance(pair_feats, np.ndarray):
            pair_feats = pair_feats[indices]
            indices = None
        if self.base.valid and self.base.x_knots.size >= 2 and pair_irt.size >= 8192:
            return np.asarray(ext.predict_dia_rt(
                pair_irt, self.base.x_knots, self.base.y_knots,
                pair_feats, self.mu_s, self.inv_sd_s, self.beta,
                float(self.bias), float(self.base.rt_min), float(self.base.rt_max),
                int(max(1, n_threads)), indices,
            ), dtype=np.float64)
        pred = self.base.predict(pair_irt)
        if self.beta is not None and pair_feats is not None and self.mu_s is not None and self.inv_sd_s is not None:
            if isinstance(pair_feats, ext.DiaRtRows):
                pair_feats = pair_feats[indices if indices is not None else np.arange(pair_irt.size)]
            z = np.clip((pair_feats - self.mu_s) * self.inv_sd_s, -8.0, 8.0)
            pred = pred + np.asarray(ext.det_matvec_f64(np.ascontiguousarray(z, dtype=np.float64), np.ascontiguousarray(self.beta, dtype=np.float64), float(self.bias), int(max(1, n_threads))), dtype=np.float64)
        return np.clip(pred, self.base.rt_min, self.base.rt_max)

    def window_pairs(self, pair_irt: np.ndarray, pair_feats: np.ndarray | ext.DiaRtRows | None = None, n_sigma: float = 5.0, n_threads: int = 1, peak: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Where to look for peaks: `n_sigma` standard deviations of the predicted time around it, or of an elution peak (`peak`, minutes) where that is wider."""
        if not self.valid:
            return (
                np.full(pair_irt.shape, self.base.rt_min, dtype=np.float32),
                np.full(pair_irt.shape, self.base.rt_max, dtype=np.float32),
            )
        pred = self.predict_pairs(pair_irt, pair_feats, n_threads=n_threads)
        half = max(n_sigma * peak, n_sigma * self.sigma_rt, self.tail_half_min)
        lo = np.clip(pred - half, self.base.rt_min, self.base.rt_max).astype(np.float32)
        hi = np.clip(pred + half, self.base.rt_min, self.base.rt_max).astype(np.float32)
        return lo, hi


def _fit_huber_ridge(Zt: np.ndarray, r: np.ndarray, lam: float, sig: float) -> tuple[np.ndarray, float]:
    b_arr, b0 = ext.det_fit_huber_ridge(
        np.ascontiguousarray(Zt, dtype=np.float64),
        np.ascontiguousarray(r, dtype=np.float64),
        float(lam),
        float(max(1e-6, sig)),
    )
    return np.asarray(b_arr, dtype=np.float64), float(b0)


def _fit_dia_rt_model(
    irt: np.ndarray,
    rt_obs: np.ndarray,
    rt_min: float,
    rt_max: float,
    seq_feats: np.ndarray | None = None,
    finest: float = 1e-3,
) -> _DiaRTModel:
    """Fit smooth monotone RT + inner-CV permutation-invariant Huber-Ridge residual (OOF MAD scale). No time is known better than `finest`, the time from
    one spectrum of an isolation window to the next."""
    irt = np.asarray(irt, dtype=np.float64)
    rt_obs = np.asarray(rt_obs, dtype=np.float64)
    ok = np.isfinite(irt) & np.isfinite(rt_obs)
    if int(ok.sum()) < 20 or float(np.std(irt[ok])) < 1e-6:
        bm = MonotoneRTModel(np.array([0.0, 1.0]), np.array([rt_min, rt_max]), max(1.0, 0.5 * (rt_max - rt_min)), rt_min, rt_max, False)
        return _DiaRTModel(bm, sigma_rt=bm.sigma_rt, valid=False)

    x = irt[ok]
    y = rt_obs[ok]
    S = seq_feats[ok] if seq_feats is not None else None
    ord_i = np.argsort(x, kind="mergesort")
    x, y = x[ord_i], y[ord_i]
    if S is not None:
        S = S[ord_i]

    xk, yk = _fit_smooth_monotone_curve(x, y, rt_min, rt_max)
    # 5-fold rank-stratified OOF residuals for base monotone curve
    n = x.size
    if n >= 40:
        oof_base = np.empty(n, dtype=np.float64)
        fid = np.arange(n) % 5
        for k in range(5):
            vm = fid == k
            fx, fy = _fit_smooth_monotone_curve(x[~vm], y[~vm], rt_min, rt_max)
            oof_base[vm] = np.interp(x[vm], fx, fy)
        sig_base = max(finest, 1.4826 * float(np.median(np.abs(y - oof_base))))
    else:
        oof_base = np.interp(x, xk, yk)
        sig_base = max(finest, 1.4826 * float(np.median(np.abs(y - oof_base))))

    span = max(1e-6, rt_max - rt_min)
    valid_base = bool(sig_base < 0.45 * span)
    bm = MonotoneRTModel(xk, yk, sig_base, rt_min, rt_max, valid_base)
    if not valid_base or S is None or n < 120:
        _th0 = min(float(np.percentile(np.abs(y - oof_base), 99.5)), 16.0 * sig_base) if (valid_base and n >= 200) else 0.0
        return _DiaRTModel(bm, sigma_rt=sig_base, valid=valid_base, tail_half_min=_th0)

    # Select Huber-Ridge penalty strictly via 3-fold OOF MAD; keep Ridge ONLY if it genuinely beats base!
    mu_s = np.mean(S, axis=0)
    sd_s = np.std(S, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_sd_s = np.where(sd_s > 1e-6, 1.0 / sd_s, 0.0)
    Z_all = np.clip((S - mu_s) * inv_sd_s, -8.0, 8.0)
    r_oof = y - oof_base
    fid3 = np.arange(n) % 3
    best_lam: float | None = None
    best_sig = sig_base
    for lam in (10.0, 40.0, 150.0, 600.0, 2500.0):
        pred_r = np.empty(n, dtype=np.float64)
        for k in range(3):
            vm = fid3 == k
            bk, b0 = _fit_huber_ridge(Z_all[~vm], r_oof[~vm], lam, sig_base)
            pred_r[vm] = np.asarray(ext.det_matvec_f64(np.ascontiguousarray(Z_all[vm], dtype=np.float64), bk, float(b0), 1), dtype=np.float64)
        sig_c = max(finest, 1.4826 * float(np.median(np.abs(r_oof - pred_r))))
        if sig_c < best_sig * 0.99:
            best_sig = sig_c
            best_lam = lam

    if best_lam is None:
        _th = min(float(np.percentile(np.abs(r_oof), 99.5)), 16.0 * sig_base) if n >= 200 else 0.0
        return _DiaRTModel(bm, sigma_rt=sig_base, valid=True, tail_half_min=_th)
    beta, bias = _fit_huber_ridge(Z_all, r_oof, best_lam, sig_base)
    _zb_all = np.asarray(ext.det_matvec_f64(np.ascontiguousarray(Z_all, dtype=np.float64), beta, float(bias), 1), dtype=np.float64)
    _th2 = min(float(np.percentile(np.abs(r_oof - _zb_all), 99.5)), 16.0 * best_sig) if n >= 200 else 0.0
    return _DiaRTModel(bm, mu_s=mu_s, inv_sd_s=inv_sd_s, beta=beta, bias=bias, sigma_rt=best_sig, valid=True, tail_half_min=_th2)


def _best_peak_indices(
    indices: np.ndarray,
    scores: np.ndarray,
    peak_rank: np.ndarray,
    entity_key: np.ndarray,
    contiguous: bool = False,
) -> np.ndarray:
    """Deterministically select single best peak per entity_key (tie-break: smallest peak_rank)."""
    n = indices.size
    if n <= 1:
        return indices
    if contiguous:
        return np.asarray(ext.best_peak_contiguous(
            np.ascontiguousarray(indices, dtype=np.int32),
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(peak_rank, dtype=np.int32),
            np.ascontiguousarray(entity_key, dtype=np.int64),
        ), dtype=indices.dtype)
    ek = entity_key[indices]
    sc = scores[indices]
    pr = peak_rank[indices]
    ord_i = np.lexsort((pr, -sc, ek))
    ek_s = ek[ord_i]
    first = np.concatenate(([True], ek_s[1:] != ek_s[:-1]))
    return indices[ord_i[first]]


def _delta_rank_peak_contiguous(
    scores: np.ndarray,
    entity_key: np.ndarray,
) -> np.ndarray:
    """Compute score gap vs best rival peak of the same precursor in O(N) for contiguous entities."""
    return ext.peak_gaps(scores, entity_key)


def _fast_mk_qvalues(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    m: int,
    n_pairs_u: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if scores.size >= 10000 and n_pairs_u > 0:
        return ext.multi_knockoff_paired_dense(
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(is_target, dtype=np.uint8),
            np.ascontiguousarray(pair_ids, dtype=np.int64),
            int(n_pairs_u), int(m),
        )
    return multi_knockoff_qvalues(scores, is_target, pair_ids, m)


def _fast_collapse_and_fdr(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    entity_keys: np.ndarray,
    m: int,
    n_entities: int = 0,
    n_pairs_u: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if scores.size >= 10000 and n_entities > 0 and n_pairs_u > 0:
        return ext.collapse_and_mk_q_dense(
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(is_target, dtype=np.uint8),
            np.ascontiguousarray(pair_ids, dtype=np.int64),
            np.ascontiguousarray(entity_keys, dtype=np.int64),
            int(n_entities), int(n_pairs_u), int(m),
        )
    return collapse_and_fdr(scores, is_target, pair_ids, entity_keys, m)


def _uniform_subsample(arr: np.ndarray, cap: int) -> np.ndarray:
    """Deterministic golden-ratio Weyl stratified subsample: strictly increasing (0 duplicates for all n > cap), avoiding systematic integer-period aliasing."""
    n = int(arr.size)
    if cap <= 0 or n <= cap:
        return arr
    k = np.arange(cap, dtype=np.int64)
    lo = (k * n) // cap
    hi = ((k + 1) * n) // cap
    u = (k.astype(np.float64) * 0.6180339887498949) % 1.0
    idx = lo + np.floor(u * (hi - lo).astype(np.float64)).astype(np.int64)
    return arr[idx]


def _hgb_unique_base_cols(X_f32: np.ndarray) -> np.ndarray | None:
    """Return sorted column indices keeping col 0 and removing exact-constant or exact-bitwise-duplicate
    earlier columns across all rows of float32 X_f32 (returns None if all columns are retained).
    Keeping col 0 preserves the root histogram sum; bitwise uint32 comparison keeps +/-0.0 distinct."""
    n, d = X_f32.shape
    if n < 2 or d < 2 or not X_f32.flags.c_contiguous or X_f32.dtype != np.float32:
        return None
    u = X_f32.view(np.uint32)
    step = max(1, n // 4096)
    us = u[::step]
    s_hash: dict[bytes, list[int]] = {us[:, 0].tobytes(): [0]}
    keep = [0]
    for j in range(1, d):
        sj = us[:, j]
        if bool(np.all(sj == sj[0])) and bool(np.all(u[:, j] == u[0, j])):
            continue
        key = sj.tobytes()
        is_dup = False
        for i in s_hash.get(key, ()):
            if np.array_equal(u[:, i], u[:, j]):
                is_dup = True
                break
        if not is_dup:
            s_hash.setdefault(key, []).append(j)
            keep.append(j)
    if len(keep) == d:
        return None
    return np.asarray(keep, dtype=np.intp)


def _score_hgb_indexed(
    clf: Any,
    trees: tuple[Any, ...] | None,
    X_f32: np.ndarray,
    X_dyn: np.ndarray,
    idx: np.ndarray,
    n_threads: int,
    keep_base: np.ndarray | None = None,
) -> np.ndarray:
    del clf, keep_base
    if trees is None:
        raise ValueError("_score_hgb_indexed requires compiled C++20 HistGBDT trees")
    return np.asarray(ext.score_hgb_trees_indexed(
        X_f32, X_dyn, np.ascontiguousarray(idx, dtype=np.int32), *trees, int(n_threads),
    ), dtype=np.float64)


def _build_pa_large_str(items: Sequence[str]) -> Any:
    try:
        import pyarrow as pa  # type: ignore
        return pa.array(items, type=pa.large_string())
    except ImportError:
        return np.asarray(items, dtype=object)


def _take_str_series(arr: Any, idx: np.ndarray) -> Any:
    if isinstance(arr, np.ndarray):
        return arr[idx]
    return pd.arrays.ArrowExtensionArray(arr.take(idx))


_DIA_STAG_COLS = frozenset((
    "stag_area_ratio", "stag_med_ratio", "stag_spec_cos",
    "stag_log_ratio_mad", "stag_trace_corr", "stag_demux_frac",
))

_DIA_ABS_PPM_COLS = frozenset((
    "frag_rms_err", "frag_w_abs_ppm", "frag_abs_med_ppm",
    "abs_ms1_z", "all_w_abs_ppm", "sec_w_abs_ppm", "xby_ppm_rms",
    "frag_mass_ll", "all_frag_mass_ll", "frag_tight_frac",
))



def _sanov_mk_mask(
    scores: np.ndarray,
    is_t: np.ndarray,
    pid: np.ndarray,
    win: np.ndarray,
    q: np.ndarray,
    m: int,
    alpha: float = 0.01,
) -> np.ndarray:
    """Target pair-winner indices passing Sanov-KL pure-null FWER (<= alpha^2) and variance-matched MK+ q <= sqrt(alpha^2 + 1/(m^2*k))."""
    w_all = np.flatnonzero(win)
    if w_all.size == 0:
        return w_all
    w_ord = w_all[np.lexsort((pid[w_all], is_t[w_all].astype(np.int8), -scores[w_all]))]
    t_flag = is_t[w_ord]
    if not t_flag.any():
        return np.empty(0, dtype=np.int64)
    k_cum = np.cumsum(t_flag, dtype=np.float64)
    d_cum = np.cumsum(~t_flag, dtype=np.float64)
    tw = w_ord[t_flag]
    k_arr = k_cum[t_flag]
    d_arr = d_cum[t_flag]
    n_tot = k_arr + d_arr
    p0 = 1.0 / (float(m) + 1.0)
    phat = np.clip(k_arr / n_tot, 1e-12, 1.0 - 1e-12)
    kl = np.where(
        phat > p0,
        n_tot * (phat * np.log(phat / p0) + (1.0 - phat) * np.log((1.0 - phat) / (1.0 - p0))),
        0.0,
    )
    kl_thr = -2.0 * math.log(max(1e-12, alpha))
    eb_thr = np.sqrt(alpha * alpha + 1.0 / (float(m * m) * k_arr))
    ok = np.flatnonzero((kl >= kl_thr) & (q[tw] <= eb_thr))
    return tw[: int(ok[-1]) + 1] if ok.size > 0 else np.empty(0, dtype=np.int64)


def _mk_eb_positives(
    scores: np.ndarray,
    is_t: np.ndarray,
    pid: np.ndarray,
    m: int,
    n_pairs_dense: int,
    alpha: float = 0.01,
) -> np.ndarray:
    """Continuous finite-sample Multi-Knockoff+ positive discovery indices at target FDP alpha."""
    q, win = _fast_mk_qvalues(scores, is_t, pid, m, n_pairs_dense)
    return _sanov_mk_mask(scores, is_t, pid, win, q, m, alpha=alpha)


def _mk_eb_collapsed_mask(
    scores: np.ndarray,
    is_t: np.ndarray,
    pid: np.ndarray,
    entity_key: np.ndarray,
    m: int,
    n_entities: int,
    n_pairs_dense: int,
    alpha: float = 0.01,
) -> np.ndarray:
    """Entity-collapsed finite-sample Multi-Knockoff+ boolean discovery mask at target FDP alpha."""
    q, bm = _fast_collapse_and_fdr(scores, is_t, pid, entity_key, m, n_entities, n_pairs_dense)
    out = np.zeros(scores.size, dtype=bool)
    b_idx = np.flatnonzero(bm)
    if b_idx.size == 0:
        return out
    # Among entity-collapsed best rows, pair winners are rows whose q < 1.0 (or decoy winners reconstructed via _fast_mk_qvalues)
    q_b, win_b = _fast_mk_qvalues(scores[b_idx], is_t[b_idx], pid[b_idx], m, n_pairs_dense)
    sel = _sanov_mk_mask(scores[b_idx], is_t[b_idx], pid[b_idx], win_b, q_b, m, alpha=alpha)
    out[b_idx[sel]] = True
    return out


def _fast_pass1_oof_anchors(
    h1: dict[str, Any],
    feat_names: list[str],
    is_t1: np.ndarray,
    pid1: np.ndarray,
    pidx1: np.ndarray,
    m: int,
    n_threads: int,
    rt_z1: np.ndarray | None = None,
    shift_invariant: bool = False,
    seed_log: dict | None = None,
) -> np.ndarray:
    """Strictly out-of-fold Empirical-Bayes Multi-Knockoff+ Pass-1 anchor selection (zero count/RT-weight thresholds)."""
    n = pidx1.size
    if n < 2:
        return np.zeros(n, dtype=bool)
    _np_u = int(pid1.max()) + 1
    _ne_u = int(pidx1.max()) + 1
    folds = (((pid1.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)) & np.uint64(1)).astype(np.int32)

    raw_r = h1["rank_score"].astype(np.float64)
    X_f32 = h1["X_base"]
    d_b = X_f32.shape[1]
    fidx_p1 = {nm: i for i, nm in enumerate(feat_names)}
    i_cos_coel = fidx_p1.get("lib_cos_coel", -1)
    i_coel_p = fidx_p1.get("coel_p_wmean", -1)
    raw_c: np.ndarray | None = None
    if i_cos_coel >= 0 and i_coel_p >= 0:
        raw_c = X_f32[:, i_cos_coel].astype(np.float64) * X_f32[:, i_coel_p].astype(np.float64)

    if rt_z1 is not None:
        rt_nll = 1.5 * np.log1p(0.5 * rt_z1 * rt_z1)
        sc0 = raw_r - rt_nll
        sc_coel = (
            raw_c - (robust_mad(raw_c, floor=1e-4) / robust_mad(raw_r, floor=0.1)) * rt_nll
            if raw_c is not None
            else None
        )
        X_dyn = np.column_stack([
            (rt_z1 / (1.0 + rt_z1)).astype(np.float32),
            np.log1p(rt_z1).astype(np.float32),
        ])
    else:
        sc0 = raw_r
        sc_coel = raw_c
        X_dyn = np.empty((n, 0), dtype=np.float32)

    anch = _mk_eb_collapsed_mask(sc0, is_t1, pid1, pidx1, m, _ne_u, _np_u)
    if sc_coel is not None:
        anch_c = _mk_eb_collapsed_mask(sc_coel, is_t1, pid1, pidx1, m, _ne_u, _np_u)
        _nr, _nc = int(anch.sum()), int(anch_c.sum())
        if _nc > _nr:
            anch = anch_c
        if seed_log is not None:
            seed_log.update({"rank_n": _nr, "coel_n": _nc, "winner": "coel" if _nc > _nr else "rank"})

    d_d = X_dyn.shape[1]
    mask_cols = np.array([c in _DIA_ABS_PPM_COLS for c in feat_names], dtype=bool) if shift_invariant else None
    oof = np.zeros(n, dtype=np.float64)
    pr1 = h1["peak_rank"]
    all_ok = True
    for f in (0, 1):
        tr_idx = np.flatnonzero(folds != f).astype(np.int32)
        va_idx = np.flatnonzero(folds == f).astype(np.int32)
        if tr_idx.size < 2 or va_idx.size == 0:
            all_ok = False
            break
        tr_best = _best_peak_indices(tr_idx, sc0, pr1, pidx1, contiguous=True)
        pos = tr_best[_mk_eb_positives(sc0[tr_best], is_t1[tr_best], pid1[tr_best], m, _np_u)]
        if sc_coel is not None:
            tr_best_c = _best_peak_indices(tr_idx, sc_coel, pr1, pidx1, contiguous=True)
            pos_c = tr_best_c[_mk_eb_positives(sc_coel[tr_best_c], is_t1[tr_best_c], pid1[tr_best_c], m, _np_u)]
            if seed_log is not None:
                seed_log.setdefault("folds", []).append({"fold": int(f), "rank_n": int(pos.size), "coel_n": int(pos_c.size), "winner": "coel" if pos_c.size > pos.size else "rank"})
            if pos_c.size > pos.size:
                tr_best, pos = tr_best_c, pos_c

        neg = tr_best[~is_t1[tr_best]]
        if pos.size == 0 or neg.size == 0:
            all_ok = False
            break
        neg_fit = _uniform_subsample(neg, 120000)
        nw = float(neg.size) / float(neg_fit.size)
        fit_idx = np.concatenate((pos, neg_fit)).astype(np.int32)
        y_fit = np.empty(fit_idx.size, dtype=np.float32)
        y_fit[: pos.size] = 1.0
        y_fit[pos.size :] = 0.0
        st = _uniform_subsample(tr_best, 60000)
        mu_b = np.mean(X_f32[st], axis=0, dtype=np.float64)
        sd_b = np.std(X_f32[st], axis=0, dtype=np.float64)
        if d_d > 0:
            mu_d = np.mean(X_dyn[st], axis=0, dtype=np.float64)
            sd_d = np.std(X_dyn[st], axis=0, dtype=np.float64)
            mu = np.ascontiguousarray(np.concatenate((mu_b, mu_d)), dtype=np.float64)
            sd = np.concatenate((sd_b, sd_d))
        else:
            mu = np.ascontiguousarray(mu_b, dtype=np.float64)
            sd = sd_b
        with np.errstate(divide='ignore', invalid='ignore'):
            inv_sd = np.ascontiguousarray(np.where(sd > 1e-8, 1.0 / sd, 0.0), dtype=np.float64)
        if mask_cols is not None:
            inv_sd[:d_b][mask_cols] = 0.0
        th0 = np.zeros(d_b + d_d + 1, dtype=np.float64)
        th, _, _ = ext.fit_l2_logistic_irls_indexed(X_f32, X_dyn, fit_idx, y_fit, mu, inv_sd, 50.0, th0, 14, n_threads, nw)
        rv = ext.score_linear_indexed(X_f32, X_dyn, va_idx, mu, inv_sd, th, n_threads)
        rd = ext.score_linear_indexed(X_f32, X_dyn, _uniform_subsample(neg_fit, 40000), mu, inv_sd, th, n_threads)
        dm = float(np.median(rd))
        dd = max(1e-3, 1.4826 * float(np.median(np.abs(rd - dm))))
        oof[va_idx] = (rv - dm) / dd

    if not all_ok:
        return anch
    anch_o = _mk_eb_collapsed_mask(oof, is_t1, pid1, pidx1, m, _ne_u, _np_u)
    return anch_o if int(anch_o.sum()) > int(anch.sum()) else anch


_MOST_TURNS = 10            # rounds in which the right peaks are learned; they settle in three to six
_PILOT_PAIRS = 60_000       # of a library, whose candidates teach which ones of all the others are worth keeping
_PILOT_PEAKS = 10           # candidates of each of them
_BEYOND = 0.005             # share of its right peaks that may lie beyond the candidates that are then looked at
_GIVEN_UP = 1e-6, 1e-5      # share of the right peaks that may go as hopeless, while a run is searched and when it is done
_OUTDONE = 1000             # so many decoys score higher than what is not carried on from a run that has too little to learn from


def _family_folds(family: np.ndarray, n_folds: int) -> np.ndarray:
    """Fold of every peptide family."""
    with np.errstate(over="ignore"):
        return (((family.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)) % np.uint64(n_folds)).astype(np.int32)


def _dia_group_cv_rescore_and_pick(
    X_base: np.ndarray,
    delta_rank_peak: np.ndarray,
    feat_names: list[str],
    is_staggered: np.ndarray,
    base_score: np.ndarray,
    is_target: np.ndarray,
    pair_id: np.ndarray,
    entity_key: np.ndarray,
    peak_rank: np.ndarray,
    rt_apex: np.ndarray,
    fwhm_scans: np.ndarray,
    pair_irt: np.ndarray,
    pair_rt_feats: np.ndarray | ext.DiaRtRows,
    rt_bounds: tuple[float, ...],
    rt_model: _DiaRTModel,
    usual_fwhm: float,
    n_decoys_per_target: int,
    n_threads: int,
    n_folds: int = 3,
    cv_group_id: np.ndarray | None = None,
    rt_key: np.ndarray | None = None,
    contiguous_entities: bool = False,
    alt_base_score: np.ndarray | None = None,
    alt_delta_rank_peak: np.ndarray | None = None,
    more: np.ndarray | None = None,
    fold_train_out: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """The best peak of every precursor of a run by a judge that never saw its peptide family, with its score and its time error.

    In every fold the right peaks of the other folds are learned in rounds: a judge taught by one half of the families names the
    right peaks of the other half, until their number stops growing. Elution times and peak widths follow the right peaks.
    `rt_bounds`: first and last minute, and the best accuracy that a time can have."""
    n_rows, d_base = X_base.shape
    d_own = 6 if alt_delta_rank_peak is not None else 5
    d_dyn = d_own + (0 if more is None else more.shape[1])
    diag: dict[str, Any] = {
        "n_rows_peaks": int(n_rows),
        "n_features_raw": int(d_base + d_dyn),
        "n_features_active": 0,
        "used_rescoring": False,
        "rescorer_backend": "base",
        "converged": True,
        "rounds": [],
        "fold_pos_counts": [],
        "oof_rt_sigma_min": [],
    }
    rt_idx_src = pair_id if rt_key is None else rt_key

    def _fallback() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        b_idx = _best_peak_indices(np.arange(n_rows, dtype=np.int32), base_score, peak_rank, entity_key, contiguous=contiguous_entities)
        rt_z = np.zeros(b_idx.size, dtype=np.float64)
        if rt_model.valid and b_idx.size > 0:
            pp = rt_idx_src[b_idx]
            rt_z = np.abs(rt_apex[b_idx] - rt_model.predict_pairs(pair_irt[pp], pair_rt_feats, indices=pp)) / rt_model.sigma_rt
        return b_idx, base_score[b_idx].astype(np.float64), rt_z, diag

    if n_rows < 50 or d_base == 0:
        return _fallback()

    X_f32 = X_base if (X_base.dtype == np.float32 and X_base.flags.c_contiguous) else np.ascontiguousarray(X_base, dtype=np.float32)
    X_dyn = np.empty((n_rows, d_dyn), dtype=np.float32)
    X_dyn[:, 4] = delta_rank_peak.astype(np.float32, copy=False)
    if alt_delta_rank_peak is not None:
        X_dyn[:, 5] = alt_delta_rank_peak.astype(np.float32, copy=False)
    if more is not None:
        X_dyn[:, d_own:] = more
    stag_col_idx = np.array([i for i, c in enumerate(feat_names) if c in _DIA_STAG_COLS], dtype=np.int32)
    ns_rows_all = np.flatnonzero(~is_staggered).astype(np.int32)
    has_stag_global = bool(is_staggered.any())
    has_nonstag_global = ns_rows_all.size > 0
    ns_orig = X_f32[ns_rows_all[:, None], stag_col_idx[None, :]] if (stag_col_idx.size > 0 and has_stag_global and has_nonstag_global) else None
    if ns_orig is None:
        ns_rows_all = np.empty(0, dtype=np.int32)

    gid_src = (pair_id if cv_group_id is None else cv_group_id).astype(np.uint64)
    folds = _family_folds(gid_src, n_folds)
    n_pairs_dense = int(pair_id.max()) + 1
    # Pre-list unique active RT keys via dense boolean mask (avoids O(N log N) np.unique on 10M+ peaks)
    rt_idx_i64 = np.ascontiguousarray(rt_idx_src, dtype=np.int64)
    rt_apex_f64 = np.ascontiguousarray(rt_apex, dtype=np.float64)
    fwhm_f64 = np.ascontiguousarray(fwhm_scans, dtype=np.float64)
    seen_rt = np.zeros(int(pair_irt.size), dtype=bool)
    seen_rt[rt_idx_i64] = True
    obs_pairs = np.flatnonzero(seen_rt)
    del seen_rt
    obs_p_irt = pair_irt[obs_pairs]
    predicted = np.zeros(int(pair_irt.size), dtype=np.float64)
    rt_z = np.zeros(n_rows, dtype=np.float64)
    score = np.zeros(n_rows, dtype=np.float64)
    parts: list[np.ndarray] = []

    def judge_fold(f: int) -> bool:
        val_idx = np.flatnonzero(folds == f).astype(np.int32)
        tr_idx = np.flatnonzero(folds != f).astype(np.int32)
        if val_idx.size == 0:
            return True
        tr_best = _best_peak_indices(tr_idx, base_score, peak_rank, entity_key, contiguous=contiguous_entities)
        if int(is_target[tr_best].sum()) < 25 or int((~is_target[tr_best]).sum()) < 25:
            return False
        def _union_ent(_pri: np.ndarray, _sec: np.ndarray) -> np.ndarray:
            if _pri.size == 0:
                return _sec
            if _sec.size == 0:
                return _pri
            return np.concatenate((_pri, _sec[~np.isin(entity_key[_sec], entity_key[_pri])]))

        pos_idx = tr_best[_mk_eb_positives(
            base_score[tr_best], is_target[tr_best], pair_id[tr_best], n_decoys_per_target, n_pairs_dense
        )]
        if alt_base_score is not None:
            tr_best_a = _best_peak_indices(tr_idx, alt_base_score, peak_rank, entity_key, contiguous=contiguous_entities)
            pos_a = tr_best_a[_mk_eb_positives(
                alt_base_score[tr_best_a], is_target[tr_best_a], pair_id[tr_best_a], n_decoys_per_target, n_pairs_dense
            )]
            if pos_a.size > pos_idx.size:
                pos_idx = _union_ent(pos_a, pos_idx)
                tr_best = tr_best_a
            else:
                pos_idx = _union_ent(pos_idx, pos_a)
            del pos_a, tr_best_a
        if more is not None and more.shape[1] >= 1:
            # Exact zero-constant Fisher independent decoy-tail combination: -ln(p_base) - ln(p_direct).
            # 100% invariant to any monotone / positive rescaling (0.5x, 1x, 2x, 100x) of either score channel,
            # and assigns -ln(1) == 0 to unobserved Stage-1 precursors tied at the minimum floor.
            _dm_tr = ~is_target[tr_best]
            _nd_tr = int(_dm_tr.sum())
            if _nd_tr >= 4:
                _bs_t = base_score[tr_best]
                _de_t = more[tr_best, 0].astype(np.float64)
                _bs_ds = np.sort(-_bs_t[_dm_tr])
                _p1 = (1.0 + np.searchsorted(_bs_ds, -_bs_t, side="right")) / float(1 + _nd_tr)
                _de_floor = float(np.min(_de_t))
                _de_obs_d = _de_t[_dm_tr & (_de_t > _de_floor)]
                if _de_obs_d.size >= 4:
                    _de_ds = np.sort(-_de_obs_d)
                    _p2 = np.where(
                        _de_t > _de_floor,
                        (1.0 + np.searchsorted(_de_ds, -_de_t, side="right")) / float(1 + _de_obs_d.size),
                        1.0,
                    )
                else:
                    _p2 = np.ones_like(_p1)
                _fisher_de = -np.log(_p1) - np.log(_p2)
            else:
                _fisher_de = more[tr_best, 0].astype(np.float64)
            pos_de = tr_best[_mk_eb_positives(
                _fisher_de, is_target[tr_best], pair_id[tr_best], n_decoys_per_target, n_pairs_dense
            )]
            pos_idx = _union_ent(pos_idx, pos_de)

        if pos_idx.size == 0:
            return False

        if ns_orig is not None:
            tr_st = tr_best[is_staggered[tr_best]]
            if tr_st.size > 0:
                st_sub = _uniform_subsample(tr_st, 80000)
                stag_med = np.median(X_f32[st_sub[:, None], stag_col_idx[None, :]], axis=0).astype(np.float32)
                X_f32[ns_rows_all[:, None], stag_col_idx[None, :]] = stag_med
            else:
                X_f32[ns_rows_all[:, None], stag_col_idx[None, :]] = ns_orig

        keep_base = _hgb_unique_base_cols(X_f32)
        columns = np.concatenate((np.arange(d_base) if keep_base is None else keep_base, np.arange(d_base, d_base + d_dyn))).astype(np.int32)
        times, fwhm = rt_model, usual_fwhm

        def compare_times(rows: np.ndarray, z: np.ndarray | None = None) -> None:
            ext.fill_dia_dyn_1run(
                rows, rt_apex_f64, fwhm_f64, rt_idx_i64, predicted, float(times.sigma_rt), bool(times.valid), 1.0 / max(1.0, fwhm), X_dyn, z, int(n_threads),
            )

        def learn_times(right: np.ndarray) -> None:
            """Elution times and the usual peak width from the right peaks, and what they say about the peaks of the training folds."""
            nonlocal times, fwhm
            if right.size >= 30:
                pp = rt_idx_src[right]
                fit = _fit_dia_rt_model(pair_irt[pp], rt_apex[right], *rt_bounds[:2], pair_rt_feats[pp], *rt_bounds[2:])
                times = fit if fit.valid else times
                fwhm = max(1.0, float(np.median(fwhm_scans[right])))
            if times.valid:
                predicted[obs_pairs] = times.predict_pairs(obs_p_irt, pair_rt_feats, n_threads=n_threads, indices=obs_pairs)
            compare_times(tr_idx)

        with np.errstate(over="ignore"):
            half = (((gid_src[tr_idx] * np.uint64(0x9E3779B97F4A7C15 ^ (0x517CC1B727220A95 + f))) >> np.uint64(33)) & np.uint64(1)).astype(np.uint8)
        side = np.zeros(n_rows, dtype=np.uint8)
        side[tr_idx] = half
        judges: list[Judge | None] = [None, None]
        judged = np.empty(tr_idx.size, dtype=np.float64)
        settled = False
        for turn in range(1, _MOST_TURNS + 1):
            learn_times(pos_idx)
            chance = tr_best[~is_target[tr_best]]
            for s in (0, 1):
                right, wrong = pos_idx[side[pos_idx] != s], chance[side[chance] != s]
                if right.size == 0 or wrong.size == 0:
                    return False
                judges[s] = judge = Judge(X_f32, X_dyn, right, wrong, columns, judges[s], 42 + f + 10 * s + 100 * turn, n_threads)
                at = np.flatnonzero(half == s)
                judged[at] = judge(tr_idx[at])
            pick = _best_peak_indices(np.arange(tr_idx.size, dtype=np.int32), judged, peak_rank[tr_idx], entity_key[tr_idx], contiguous=contiguous_entities)
            found = tr_idx[pick]
            q, won = _fast_mk_qvalues(judged[pick], is_target[found], pair_id[found], n_decoys_per_target, n_pairs_dense)
            right = found[won & is_target[found] & (q <= 0.01)]
            if right.size == 0:             # nothing stands out: what the scores alone suggested stays
                settled = True
                break
            settled = turn > 1 and right.size < 1.005 * pos_idx.size
            tr_best, pos_idx = found, right
            if settled:
                break
        learn_times(pos_idx)
        fold_chance = tr_best[~is_target[tr_best]]
        if fold_train_out is not None:
            fold_train_out.append((pos_idx.copy(), fold_chance.copy()))
        judge = Judge(X_f32, X_dyn, pos_idx, fold_chance, columns, judges[0], 42 + f, n_threads)
        compare_times(val_idx, rt_z)
        score[val_idx] = judge(val_idx)
        parts.append(_best_peak_indices(val_idx, score, peak_rank, entity_key, contiguous=contiguous_entities))
        diag["n_features_active"] = max(diag["n_features_active"], judge.n_columns)
        diag["rounds"].append(turn)
        diag["fold_pos_counts"].append(int(pos_idx.size))
        diag["oof_rt_sigma_min"].append([round(float(times.sigma_rt), 4)])
        diag["converged"] &= settled
        return True

    try:
        # A fold owns its training arrays: they are released before the next one starts.
        if not all(judge_fold(f) for f in range(n_folds)):
            return _fallback()
    finally:
        if ns_orig is not None:
            X_f32[ns_rows_all[:, None], stag_col_idx[None, :]] = ns_orig
    chosen = np.sort(np.concatenate(parts), kind="mergesort")
    diag.update(used_rescoring=True, rescorer_backend="evidence+trees")
    return chosen, score[chosen], rt_z[chosen], diag


def _is_standard_carbam_modseq(ms: str) -> bool:
    if "[" not in ms and "(" not in ms:
        s = ms.replace("_", "")
        return s.isalpha() and s.isascii()
    s = ms.replace("_", "").replace("[Carbamidomethyl]", "").replace("(Carbamidomethyl)", "").replace("(UniMod:4)", "").replace("[+57.021464]", "")
    return s.isalpha() and s.isascii()



def _winner_rows(h: dict[str, np.ndarray], row: np.ndarray, run: int, rt_z: np.ndarray, base_score: np.ndarray, score: np.ndarray, gap: np.ndarray, has_mobility: bool) -> dict[str, np.ndarray]:
    """The columns of the best peaks of a run that later steps need: rows `row` of the candidates `h`."""
    out = {k: h[k][row] for k in ("prec_idx", "peak_rank", "apex_scan_idx", "rt_apex", "fwhm_scans")}
    out.update(run_idx=np.full(row.size, run, dtype=np.int32), rt_z=rt_z)
    out.update({k: h[k][row] for k in ("frag_med_ppm", "frag_mad_ppm", "ms1_ppm", "ms1_area", "xic_area", "rank_score")})
    out.update(base_score=base_score, score=score, delta_rank_peak=gap)
    out["frag_areas"] = h["frag_areas"][row]
    out["mobility"] = h["mobility"][row, 0] if has_mobility else np.zeros(row.size, dtype=np.float32)
    return out


def _learned_shares(library: SpectralLibrary, entry: np.ndarray, pattern: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Fragment intensities of the library, those of `entry` drawn to the pattern that other runs have shown. `pattern`: sum of the patterns, `seen`: of how
    many runs; the library counts like one more."""
    out = np.array(library.frag_int, dtype=np.float32)
    first = library.frag_offsets[entry]
    n = np.minimum(pattern.shape[1], library.frag_offsets[entry + 1] - first)
    row = np.repeat(np.arange(entry.size), n)
    column = np.arange(row.size) - np.repeat(np.cumsum(n) - n, n)
    at = np.repeat(first, n) + column
    stated = out[at].astype(np.float64)
    total = np.maximum(np.bincount(row, weights=stated, minlength=entry.size), 1e-300)
    out[at] = (stated + total[row] * pattern[row, column]) / (1.0 + seen[row])
    return out


def _extract_again(
    rec: dict[str, Any], library: SpectralLibrary, entry: np.ndarray, minute: np.ndarray, spread: np.ndarray, pattern: np.ndarray, seen: np.ndarray,
    sequences: tuple[bytes, np.ndarray, np.ndarray], n_pairs: int, n_threads: int,
) -> dict[str, np.ndarray]:
    """Candidate peaks of library entries in one run that is read again, each near its expected minute only."""
    ms2_tol, ms2_shift, ms1_tol, ms1_shift, width, ms1_sig, ms2_sig, first, last = rec["cal_params"]
    n, mz = int(library.n_prec), np.ascontiguousarray(library.precursor_mz, dtype=np.float64)
    window = None
    if rec["mobility"] is not None:
        window = rec["mobility"].window()
        offset, which = rec["cells"].assign(mz[entry], rec["mobility"].window(entry))
    else:
        lower, upper = (np.array([strip[k] for strip in rec["strips"]], dtype=np.float64) for k in (0, 1))
        strip = np.searchsorted(lower, mz[entry], side="right") - 1
        inside = np.flatnonzero((strip >= 0) & (mz[entry] < upper[np.maximum(0, strip)]))
        which = inside[np.argsort(strip[inside], kind="stable")]
        offset = np.concatenate([[0], np.cumsum(np.bincount(strip[inside], minlength=lower.size))]).astype(np.int64)
    offset, which = whole_pairs(offset, entry[which].astype(np.int32), library.pair_id, n_pairs)
    if which.size == 0:
        return {}
    half = 5.0 * spread + rec["reach"]
    lo, hi, centre = np.full(n, last + 1.0, dtype=np.float32), np.full(n, first - 1.0, dtype=np.float32), np.zeros(n, dtype=np.float32)
    lo[entry], hi[entry], centre[entry] = np.clip(minute - half, first, last), np.clip(minute + half, first, last), minute
    index = ext.build_dia_run_index(_load_run(rec["path"], n_threads), rec["ms1_scans"], [s[2] for s in rec["strips"]], [s[3] for s in rec["strips"]], n_threads)
    ext.give_back_memory()
    h = ext.score_dia_all_strips_packed(
        index, offset, which, mz, np.ascontiguousarray(library.charge, dtype=np.int32), lo, hi,
        np.ascontiguousarray(library.frag_offsets, dtype=np.int64), np.ascontiguousarray(library.frag_mz, dtype=np.float64), _learned_shares(library, entry, pattern, seen),
        ms2_tol, ms2_shift, ms1_tol, ms1_shift, width, 3, n_threads, 0.25, np.ascontiguousarray(library.pair_id, dtype=np.int32), *sequences, True,
        centre, float(np.median(spread)), 2, ms1_sig, ms2_sig, *_mobility_arguments(rec["mobility"], window, n),
    )
    if h["prec_idx"].size == 0:
        return {}
    if rec["mobility"] is not None and window is None:
        h = one_list_per_entry(h, 3)
    direct, at = None if library.direct is None else library.direct.get(rec["fp"]), h["prec_idx"]
    more = _side_by_side(
        None if direct is None else direct.columns(at, h["rt_apex"].astype(np.float64), h["fwhm_scans"].astype(np.float64) * rec["cycle"]),
        None if rec["mobility"] is None else rec["mobility"].evidence(at, h["mobility"]),
    )
    return h if more is None else {**h, "more": more}


def _join_dia_winners(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Consume private winner arrays in run order; never retain two complete matrices."""
    if len(parts) == 1:
        return parts[0]
    n = sum(len(part["prec_idx"]) for part in parts)
    out: dict[str, np.ndarray] = {}
    for name in tuple(parts[0]):
        dtype = np.result_type(*(part[name].dtype for part in parts))
        column = np.empty((n, *parts[0][name].shape[1:]), dtype=dtype)
        offset = 0
        for part in parts:
            rows = part.pop(name)
            end = offset + len(rows)
            column[offset:end] = rows
            offset = end
            del rows
        out[name] = column
    return out


@dataclass
class _DirectSearch:
    """What the direct search of one DIA run found: the winner of every isotope envelope, and a fragment spectrum for every
    peptide found at 1% error."""
    fingerprint: tuple[Any, ...]
    span: tuple[float, float]   # first and last minute
    windows: np.ndarray         # isolation windows: rows of lower and upper end
    info: dict[str, Any]
    key: np.ndarray             # form and charge of every winner (own_library.form_keys)
    minute: np.ndarray
    score: np.ndarray
    wins: np.ndarray            # forms (form_signatures) and charges, as form * 8 + charge, that won with at least the median score of decoys
    times: pd.DataFrame         # the peptides at 1% error: key, minute and mobility
    found: pd.DataFrame | None = None       # the same with all that a library learns from; row i belongs to spectrum i of `spectra`
    spectra: Any | None = None              # their b and y ions with the amplitudes that follow the elution


class _Teachers:
    """The best spectrum of every peptide form and charge that the direct searches of all runs have found: what a library learns from."""

    def __init__(self) -> None:
        self.found: pd.DataFrame | None = None
        self.spectra: Any | None = None

    def add(self, run: _DirectSearch) -> None:
        """Takes the spectra of a run over; of the run only the times stay."""
        new, spectra, run.found, run.spectra = run.found, run.spectra, None, None
        if new is None or not len(new):
            return
        new["run"], new["row"] = repr(run.fingerprint), np.arange(len(new))
        if self.found is None:
            self.found, self.spectra = new, spectra
            return
        old = self.found
        at = pd.Index(old["key"]).get_indexer(new["key"])
        a, b = new[["score", "run"]].to_numpy(dtype=object), old[["score", "run"]].to_numpy(dtype=object)[at]
        better = (at < 0) | (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] < b[:, 1]))
        stays = np.ones(len(old), dtype=bool)
        stays[at[better & (at >= 0)]] = False
        rows = np.flatnonzero(stays), np.flatnonzero(better)
        self.found = pd.concat([old.iloc[rows[0]], new.iloc[rows[1]]], ignore_index=True)
        self.spectra = ext.join_runs([ext.take_spectra(x, k.astype(np.int32)) for x, k in zip((self.spectra, spectra), rows)])


def _search_directly(run: Any, database: _DdaDatabase, cvar: list[tuple[int, str, float]], n_threads: int) -> _DirectSearch:
    """Search every isotope envelope inside the isolation windows of a DIA run against its whole fragment spectrum."""
    laps: dict[str, float] = {}
    last = [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter()
        laps[name], last[0] = round(now - last[0], 1), now

    m, meta = _N_DECOYS_PER_TARGET, run.metadata()
    is_hr, spacing = detect_ms2_resolution(run, meta)
    fingerprint = _run_content_fingerprint(run, meta)[0]
    if run.has_mobility:
        run = sliced(ext, run, True, n_threads)
        meta = run.metadata()
        lap("mobility slices")
    fragment_spectra = np.flatnonzero(meta["ms_level"] == 2)
    windows = np.column_stack([meta["iso_lower"][fragment_spectra], meta["iso_upper"][fragment_spectra]]).astype(np.float64)
    windows = np.unique(np.round(windows[(windows[:, 0] > 0) & (windows[:, 1] > windows[:, 0])], 1), axis=0)
    if windows.size == 0:
        windows = np.array([[380.0, 1000.0]])
    span = (float(np.min(meta["rt_min"])), float(np.max(meta["rt_min"])))
    cal = calibrate_direct(run, database, is_hr, spacing, fragment_spectra, n_threads)
    lap("calibration")
    masses, mod_mass = database.residue_masses, database.mod_masses
    tol = ext.FragmentTolerance(cal.frag_tol_ppm, cal.frag_tol_da, cal.frag_shift_ppm, cal.frag_shift_da)
    envelopes = ext.unmix_spectra(run, no_matches(), masses, tol, cal.pre_shift_ppm, cal.pre_tol_ppm, database.phospho, n_threads)
    if run.has_mobility:
        envelopes = at_home(ext, run, envelopes, cal.pre_tol_ppm)
    lap("envelopes")
    n_envelopes = len(envelopes)
    blocks = [h for h in database.search_further(run, cal, envelopes) if len(h["spec_idx"]) > 0]
    del envelopes
    lap("search")
    info: dict[str, Any] = {
        "n_queries": n_envelopes, "n_matches": 0, "n_peptides_first": 0, "n_peptides": 0, "seconds": laps, "n_anchors": cal.n_anchors,
        "mass_errors_ppm": [round(v, 2) for v in (cal.pre_shift_ppm, cal.pre_sigma_ppm, cal.pre_tol_ppm, cal.frag_shift_ppm, cal.frag_sigma_ppm, cal.frag_tol_ppm)],
    }
    nothing = np.zeros(0, dtype=np.int64)
    result = _DirectSearch(fingerprint, span, windows, info, nothing, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), nothing, pd.DataFrame({"key": nothing, "rt_min": np.zeros(0), "mobility": np.zeros(0)}))
    if not blocks:
        return result
    hits = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    del blocks
    sequences = database.sequences(hits)
    gc.collect()
    ext.give_back_memory()
    models, known = None, None
    for look in ("first", "second"):
        # What the first look is sure of teaches the second when every peptide elutes and how its spectrum looks.
        df, gid, _, of_hit = _dda_match_frame(hits, database, run, "", 0, span, cal, cvar, n_threads, known, sequences)
        if look == "second":
            del hits, sequences, of_hit
            gc.collect()
            ext.give_back_memory()
        is_t, pair = df["is_target"].to_numpy(dtype=bool), df["pair_id"].to_numpy(dtype=np.int64)
        member, x = pair * (m + 1) + df["decoy_rank"].to_numpy(dtype=np.int64), evidence_matrix(df)
        if models is not None:
            df[list(AGREEMENT_COLUMNS)] = models.agreement(run, match_table(df, mod_mass), model_folds(gid), None, n_threads)
            x = np.hstack([x, df[list(AGREEMENT_COLUMNS)].to_numpy(dtype=np.float64)])
        # Every kind of form competes with its own decoys only.
        kinds = mod_kind(df[["mod_type0", "mod_type1"]].to_numpy())
        group = peptidoform_strata(df["semi"].to_numpy() if "semi" in df.columns else np.zeros(len(df), dtype=np.uint8), kinds)
        peptide = np.where((df[["mod_type0", "mod_type1"]].to_numpy() > 63).any(axis=1), 0, df["decoy_rank"].to_numpy())
        kind = np.unique(group, return_inverse=True)[1].astype(np.int64)
        n_kinds = int(kind.max()) + 1
        score, _ = group_cv_rescore(x, df["base_score"].to_numpy(dtype=np.float64), is_t, pair, m, n_folds=3, cv_group_ids=gid, n_threads=n_threads)
        score = look_again_at_modified(
            score, is_t, group, gid, peptide, df["rt_min"].to_numpy(dtype=np.float64), df["rt_z"].to_numpy(), df["charge"].to_numpy(), df["pep_len"].to_numpy(),
            df[["ms1_iso_cos", "ms1_log_int", "abs_pre_z"]].to_numpy(), n_threads,
        )
        # What is found at 1% error teaches, with no kind of form above 5%.
        q, best = collapse_and_fdr(score, is_t, pair * n_kinds + kind, member * n_kinds + kind, m)
        hit = best & is_t & (q <= 0.01) & (stratified_collapse_and_fdr(score, is_t, pair, member, m, group)[0] <= 0.05)
        lap(f"{look} look")
        if look == "first":
            info |= {"n_matches": len(df), "n_peptides_first": int(hit.sum())}
            if not hit.any():
                break
            known = of_hit[hit]
            del of_hit, is_t, pair, member, x, kinds, group, peptide, kind, q, best
            gc.collect()
            ext.give_back_memory()
            models, _ = fit_spectrum_models(run, df, score, hit, gid, mod_mass, masses, tol, n_threads)
            del df, gid, score, hit
            gc.collect()
            ext.give_back_memory()
        else:
            del models
    hits = None
    result.key = form_keys(pair, df["decoy_rank"].to_numpy(), df[["mod_pos0", "mod_pos1"]].to_numpy(), df[["mod_type0", "mod_type1"]].to_numpy(), df["charge"].to_numpy(), m + 1)
    result.minute = df["rt_min"].to_numpy(dtype=np.float32)
    result.score = score.astype(np.float32)
    form = form_signatures(pair, df[["mod_type0", "mod_type1"]].to_numpy())
    result.wins = np.unique(((form << 3) | (result.key & 7))[score >= (-np.inf if is_t.all() else np.median(score[~is_t]))])
    rows = np.flatnonzero(hit)
    info["n_peptides"] = int(rows.size)
    if rows.size:
        best = rows[np.argsort(-score[rows], kind="stable")[:2000]]
        _, _, profile = ext.elution_spectra(run, match_table(df.iloc[best], mod_mass), masses, tol, 200.0, 1800.0, 12, 2.0, n_threads)
        sigma = elution_width(profile)
        found = df.iloc[rows].reset_index(drop=True)
        result.spectra, along, _ = ext.elution_spectra(run, match_table(found, mod_mass), masses, tol, 200.0, 1800.0, int(np.ceil(3.0 * sigma)), sigma, n_threads)
        at, z = found["spec_idx"].to_numpy(dtype=np.int32), found["charge"].to_numpy(dtype=np.float64)
        found = found[["sequence", "charge", "mod_pos0", "mod_type0", "mod_pos1", "mod_type1", "rt_min", "calc_mass"]].copy()
        mz = (found["calc_mass"].to_numpy(dtype=np.float64) / z + _MASS_PROTON) * (1.0 + 1e-6 * cal.pre_shift_ppm)
        found["mobility"] = np.asarray(ext.survey_mobility(run, at, mz, cal.pre_tol_ppm), dtype=np.float64) if run.has_mobility else np.nan
        found["family"], found["score"], found["key"] = gid[rows], score[rows], result.key[rows]
        result.found, result.times = found, found[["key", "rt_min", "mobility"]].copy()
        info |= {"elution_sigma_spectra": round(sigma, 2), "coelution": round(float(np.median(along)), 3)}
        lap("elution spectra")
    return result


def _union(parts: list[np.ndarray]) -> np.ndarray:
    """Sorted distinct values of many sorted lists; merged when as many are waiting as are known, so that the work stays proportional to what is read."""
    known, waiting = np.zeros(0, dtype=np.int64), []
    for k, part in enumerate(parts, 1):
        waiting.append(part)
        if k == len(parts) or sum(map(len, waiting)) >= known.size:
            known, waiting = np.unique(np.concatenate([known, *waiting])), []
    return known


def _reference(searches: list[_DirectSearch]) -> int:
    """The run with the most peptides."""
    return min(range(len(searches)), key=lambda k: (-len(searches[k].times), searches[k].fingerprint))


def _common_times(searches: list[_DirectSearch], keys: np.ndarray) -> np.ndarray:
    """Median minutes of peptide forms over the runs that found them, on the scale of the run with the most of them. A run that shares fewer than 20 forms with
    it tells no time; a form that only such runs have found gets NaN."""
    reference = searches[_reference(searches)]
    base, parts = reference.times.groupby("key")["rt_min"].median(), []
    for s in searches:
        minute = s.times["rt_min"].to_numpy(dtype=np.float64)
        if s is not reference and minute.size:
            own = s.times.groupby("key")["rt_min"].median()
            shared = own.index.intersection(base.index)
            curve = fit_monotone_rt(own.loc[shared].to_numpy(), base.loc[shared].to_numpy(), *reference.span) if len(shared) >= 20 else None
            minute = curve.predict(minute) if curve is not None and curve.valid else np.full(minute.size, np.nan)
        parts.append(pd.Series(minute, index=s.times["key"].to_numpy()))
    return pd.concat(parts).groupby(level=0).median().reindex(keys).to_numpy(dtype=np.float64)


def _common_mobilities(searches: list[_DirectSearch], keys: np.ndarray) -> np.ndarray:
    """Median mobilities of peptide forms over the runs that found them, on the scale of the run with the most of them, from which others may be off by a constant."""
    reference = searches[_reference(searches)]
    base, parts = reference.times.groupby("key")["mobility"].median(), []
    for s in searches:
        mobility = s.times["mobility"].to_numpy(dtype=np.float64)
        if s is not reference and np.isfinite(mobility).any():
            off = (s.times.groupby("key")["mobility"].median() - base).dropna()
            mobility = mobility - (float(off.median()) if off.size else 0.0)
        parts.append(pd.Series(mobility, index=s.times["key"].to_numpy()))
    return pd.concat(parts).groupby(level=0).median().reindex(keys).to_numpy(dtype=np.float64)


def _library_of_runs(
    searches: list[_DirectSearch], teachers: _Teachers, database: _DdaDatabase, fasta_path: Path,
    enz: tuple[str, int, int, int, int], cvar: list[tuple[int, str, float]], n_threads: int,
) -> tuple[SpectralLibrary, dict[str, Any]]:
    """The spectral library that DIA runs make for themselves from what their direct searches found."""
    t0 = time.perf_counter()
    m = _N_DECOYS_PER_TARGET
    _, enz_code, min_len, max_len, _ = enz
    ph_codes = _phospho_mod_codes(cvar)
    searches = sorted(searches, key=lambda s: s.fingerprint)
    windows = np.unique(np.concatenate([s.windows for s in searches]), axis=0)
    window = (float(windows[:, 0].min()), float(windows[:, 1].max()))
    info: dict[str, Any] = dict(searches[0].info) if len(searches) == 1 else {"runs": [s.info for s in searches], "n_peptides": sum(s.info["n_peptides"] for s in searches)}
    if teachers.found is None:
        info["library_source"] = "own_fallback_insilico"
        if enz_code in (1, 5):
            info["fallback_max_precursors"] = 200_000
        return build_insilico_library(
            ext, fasta_path, mz_min=window[0], mz_max=window[1], n_decoys_per_target=m,
            max_precursors=200_000 if enz_code in (1, 5) else None,
            enzyme_code=enz_code, min_len=min_len, max_len=max_len,
            n_shards=max(16, database.n_shards) if enz_code in (1, 5) else database.n_shards,
        ), info
    masses, mod_mass = database.residue_masses, database.mod_masses
    found, spectra = teachers.found, teachers.spectra
    found["spec_idx"] = np.arange(len(found), dtype=np.int32)
    found = found.sort_values(["run", "row"], ignore_index=True)
    gid = found["family"].to_numpy(dtype=np.uint64)
    models, fold = fit_spectrum_models(spectra, found, found["score"].to_numpy(dtype=np.float64), np.ones(len(found), dtype=bool), gid, mod_mass, masses, ext.FragmentTolerance(0.5, 0.0, 0.0, 0.0), n_threads, use_attention=True)
    angle = models.agreement(spectra, match_table(found, mod_mass), fold, None, n_threads)[:, 0]
    minute = _common_times(searches, found["key"].to_numpy())
    unique, inverse = np.unique(found["sequence"].to_numpy(dtype=object).astype(str), return_inverse=True)
    kinds = found[["mod_type0", "mod_type1"]].to_numpy()
    span = searches[_reference(searches)].span
    _, retention = fit_rt_model(
        unique.tolist(), inverse, minute, np.asarray(ext.analytical_irts(unique.tolist()))[inverse], (kinds == 1).sum(axis=1).astype(np.int32), np.isin(kinds, ph_codes).sum(axis=1).astype(np.int32),
        found["charge"].to_numpy(dtype=np.int32), assign_group_folds(gid), [np.isfinite(minute)] * 3, *span, n_threads,
    )
    mobility = None
    seen_at = _common_mobilities(searches, found["key"].to_numpy())
    if np.isfinite(seen_at).any():
        z = found["charge"].to_numpy(dtype=np.int32)
        _, mobility = fit_rt_model(
            unique.tolist(), inverse, 1e3 * seen_at, mobility_index(found["calc_mass"].to_numpy(dtype=np.float64), z), (kinds == 1).sum(axis=1).astype(np.int32), np.isin(kinds, ph_codes).sum(axis=1).astype(np.int32),
            z, assign_group_folds(gid), [np.isfinite(seen_at)] * 3, 1e3 * float(np.nanmin(seen_at)), 1e3 * float(np.nanmax(seen_at)), n_threads,
        )
        mobility = mobility if mobility.valid else None
    # Every peptide without missed cleavage that a specific protease makes enters at charges 2 and 3, unmodified and with one methionine
    # oxidized, and so does every modified form of a peptide that was found. Beyond them enters every form and charge that won an
    # envelope in the direct search with at least the median score of decoys, be it as target or as decoy. The library holds only the
    # kinds of forms that were found: of others nobody knows when they elute.
    frag_win = (max(200.0, models.mz_lo), min(1800.0, models.mz_hi))
    shown = np.unique(np.append(peptidoform_strata(np.zeros(len(found), dtype=np.uint8), mod_kind(kinds)), 0))
    wins = _union([s.wins for s in searches])
    wins = wins[np.isin(signature_strata(wins >> 3), shown)]
    whole = np.unique(found["key"].to_numpy(dtype=np.int64)[(kinds == 0).all(axis=1)] >> 33) // (m + 1)
    every_plain = database.n_shards == 1 and enz_code not in (1, 5)
    lib_chunks: list[SpectralLibrary] = []
    n_plain, n_groups = 0, 0
    of_part, number = database._pair_ids.inverse() if database.n_shards > 1 else (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64))
    for shard in range(database.n_shards):
        won, known = wins, whole
        if database.n_shards > 1:           # pairs are numbered within their part of the database
            won, known = wins[of_part[wins >> 19] == shard], number[whole[of_part[whole] == shard]]
            won = (number[won >> 19] << 19) | (won & 0x7FFFF)
            if won.size == 0:
                continue
        part = database.open_shard(shard)
        pairs = np.arange(int(part.n_pairs), dtype=np.int64)
        if database.n_shards > 1:
            pairs = np.full(int(part.n_pairs), -1, dtype=np.int64)
            pairs[number[of_part == shard]] = np.flatnonzero(of_part == shard)
        form, missed = part.target_forms()
        mods = form & 0xFFFF                # 0: none, 1: one methionine oxidized
        always = np.unique(form[(every_plain & (missed == 0) & (mods <= 1)) | ((mods > 0) & np.isin(form >> 16, known))])
        always = always[np.isin(signature_strata(always), shown)]
        n_plain += int(((always & 0xFFFF) == 0).sum())
        # What is known decides what is in question. Of a peptide that nobody has seen, all is: its decoys are other sequences. A
        # modified form may be wrong in the modification only if its peptide was met in another form, and a further charge in the
        # charge only: these get decoys for that, too.
        for groups in complete_groups(part, m, np.union1d(always, won >> 3), n_threads):
            _, pair, *_, kind = part.peptidoforms_at(groups[:, 0])
            of = form_signatures(pair, kind)
            at_charge, in_other_form = already_met(won, of)
            allowed = at_charge.copy()
            allowed[:, 2:4] |= np.isin(of, always)[:, None]
            at_other = at_charge.sum(axis=1, keepdims=True) > at_charge
            for rows, size in ((in_other_form, groups.shape[1]), (~in_other_form, m + 1)):
                for test, where in ((False, None), (True, windows)):
                    lib_chunks.append(predicted_library(
                        part, m, groups[rows, :size], (allowed & (at_other == test))[rows], models, masses, mod_mass, retention, window, frag_win, n_threads, pairs, ph_codes, where, mobility,
                    ))
            n_groups += int(groups.shape[0])
        del part
    library = join_libraries(lib_chunks, m, {s.fingerprint: (s.key, s.minute, s.score, s.times) for s in searches})
    info["n_wins"] = int(wins.size)
    info |= {
        "library_source": "own_learned", "n_plain": n_plain, "n_groups": n_groups, "n_entries": library.n_prec,
        "spectral_angle": [round(float(v), 3) for v in np.quantile(angle, (0.1, 0.25, 0.5, 0.75, 0.9))], "models": models.info(),
        "mobility_sigma": None if mobility is None else round(1e-3 * float(mobility.sigma), 5),
        "rt_sigma": round(float(retention.sigma), 3), "rt_valid": retention.valid, "rt_trees": [p.trees.n_trees if p.trees is not None else None for p in retention.parts.values()],
        "rt_conv": [[p.conv.epochs_trained, round(p.conv_alpha, 3)] if p.conv is not None else None for p in retention.parts.values()],
        "fragment_range": [round(models.mz_lo, 1), round(models.mz_hi, 1)], "library_seconds": round(time.perf_counter() - t0, 1),
    }
    return library, info


def _place_dia_phosphates(
    spectra: Any, requests: list[dict[str, Any]], score: np.ndarray, confident: np.ndarray, wrong: np.ndarray, family: np.ndarray, ms1_ppm: np.ndarray, ms1_tol: float,
    apex: np.ndarray, width: np.ndarray, masses: Any, tol: Any, alanine: bool, n_threads: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Where the phosphates of the peptides of one DIA run sit. Spectrum i of `spectra` holds what elutes with request i, around `apex` and with
    `width` at half height, both in cycles."""
    n = len(requests)
    sequence, charge = [str(r["sequence"]) for r in requests], np.array([r["charge"] for r in requests], dtype=np.int64)
    k = np.array([r["k_phospho"] for r in requests], dtype=np.int32)
    phosphates = [parse_mod_seq_phospho(r["mod_sequence"])[1] for r in requests]

    def table(with_phosphates: bool) -> Any:
        at = [list(zip(r["fixed_var_pos"], r["fixed_var_mass"])) + ([(p, PHOSPHATE) for p in ps] if with_phosphates else []) for r, ps in zip(requests, phosphates)]
        width = max(1, max(map(len, at)))
        pos, mass = np.full((n, width), -1, dtype=np.int16), np.zeros((n, width))
        for i, mods in enumerate(at):
            for j, (p, x) in enumerate(mods):
                pos[i, j], mass[i, j] = p, x
        return ext.MatchTable(list(range(n)), sequence, charge.tolist(), pos, mass)

    train_hit = confident if confident.any() else (wrong < 0.5)
    models, fold = fit_models(spectra, table(True), charge, score, train_hit, family, masses, tol, n_threads, open_sites=True)
    mass = np.array([r["prec_mz"] for r in requests]) * charge - _MASS_PROTON * charge
    sulfate = sulfate_share(ms1_ppm, mass, confident, ms1_tol)
    for row, s in zip(requests, sulfate.tolist()):
        row["sulfate_prob"] = s
    bare, right = table(False), (1.0 - wrong) * (1.0 - sulfate)
    peak = elution_groups(peptide_forms(requests), apex, apex - 0.5 * width, apex + 0.5 * width)
    site_model = learn_sites(spectra, models, bare, k, fold, family, peak, right, n_threads)
    return place_phosphates(spectra, models, [(bare, k, fold, None)], peak, right, site_model, alanine, requests, n_threads), site_model.info()


def _search_dia_pipeline(
    paths: list[Path],
    fasta_path: Path | None,
    library: SpectralLibrary,
    fdr: float,
    flr: float,
    n_threads: int,
    design: pd.DataFrame | None,
    at_hand: list[Any] | None = None,         # the first run, if it has been read already: who takes it out of the list is alone in holding it
    pala_req: bool = False,
    carbam_req: bool = True,
) -> CupellaResult:
    t0 = time.perf_counter()
    m = library.n_decoys_per_target
    dia_runs: list[dict[str, Any]] = []
    feat_names: list[str] = list(ext.dia_packed_feature_names())

    # Precompute target precursor m/z, library index, permutation-invariant RT features,
    # canonical I/L-peptide CV group hash & xby mask by pair_id (shared identically across runs!)
    n_pairs_u = int(library.pair_id.max()) + 1 if library.n_prec > 0 else 0
    t_pmz_arr = np.zeros(n_pairs_u, dtype=np.float64)
    t_lib_idx = np.full(n_pairs_u, -1, dtype=np.int32)
    pair_irt = np.zeros(n_pairs_u, dtype=np.float64)
    pair_charge = np.zeros(n_pairs_u, dtype=np.int32)
    pair_seqs = [""] * n_pairs_u
    pair_il = [""] * n_pairs_u
    pair_use_xby = np.zeros(n_pairs_u, dtype=np.uint8)
    pair_cv_gid = np.zeros(n_pairs_u, dtype=np.uint64)
    pair_phos_info: dict[int, tuple[int, list[int], list[float], bool]] = {}
    if library.n_prec > 0:
        t_pos = np.flatnonzero(library.decoy_rank == 0)
        t_pids = library.pair_id[t_pos]
        t_pmz_arr[t_pids] = library.precursor_mz[t_pos]
        t_lib_idx[t_pids] = t_pos.astype(np.int32)
        pair_irt[t_pids] = library.irt[t_pos]
        pair_charge[t_pids] = library.charge[t_pos]
        pseq_lib = library.pep_seq
        mseq_lib = library.mod_seq
        for pid_v, ti in zip(t_pids.tolist(), t_pos.tolist()):
            sq = pseq_lib[ti]
            pair_seqs[pid_v] = sq
            pair_il[pid_v] = sq.replace("I", "L")
            ms_v = mseq_lib[ti]
            if _is_standard_carbam_modseq(ms_v):
                pair_use_xby[pid_v] = 1
            elif has_phospho_mod(ms_v):
                _, pp_l, fp_l, fm_l, hc_v = parse_mod_seq_phospho(ms_v)
                if pp_l:
                    pair_phos_info[pid_v] = (len(pp_l), fp_l, fm_l, hc_v)
        pair_cv_gid = sequence_cv_group_ids(pair_il)
        del t_pids, t_pos
        # Peptides and proteins of the whole library: one that was searched and not seen counts as well.
        pairs = np.flatnonzero(t_lib_idx >= 0).astype(np.int32)
        peptide_of, all_prots, off_p, ids_p_arr = ext.build_dia_il_prot_csr(pairs, t_lib_idx, pair_seqs, library.proteins)
        n_il = int(off_p.size) - 1
        pair_peptide = np.full(n_pairs_u, -1, dtype=np.int64)
        pair_peptide[pairs] = peptide_of
        space = SearchSpace.complete(off_p, ids_p_arr, len(all_prots))

    def of_rows(entry: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Pair, decoy rank and peptide of every row, and which rows may teach (all but decoys that keep the peptide of their target)."""
        pair = library.pair_id[entry].astype(np.int64)
        return pair, library.decoy_rank[entry], pair_peptide[pair], None if library.displaced is None else ~library.displaced[entry]

    pair_rt_feats = ext.DiaRtRows(pair_seqs, pair_charge, pair_irt)
    has_distinct_decoy_irt = bool(library.n_prec > 0 and np.any(library.irt != pair_irt[library.pair_id]))
    prec_rt_feats = ext.DiaRtRows(library.pep_seq, library.charge, library.irt) if has_distinct_decoy_irt else None
    use_xby_all = pair_use_xby[library.pair_id] if library.n_prec > 0 else np.empty(0, dtype=np.uint8)
    del pair_charge, pair_il, pair_use_xby, t_pmz_arr
    if library.n_prec > 0:
        seq_buf_all = "".join(library.pep_seq).encode("ascii", errors="replace")
        seq_lens = np.fromiter((len(s) for s in library.pep_seq), dtype=np.int32, count=library.n_prec)
        seq_off_all = np.empty(library.n_prec + 1, dtype=np.int32)
        seq_off_all[0] = 0
        np.cumsum(seq_lens, out=seq_off_all[1:])
        del seq_lens
    else:
        seq_buf_all = b""
        seq_off_all = np.zeros(1, dtype=np.int32)
    empty_bytes = b""
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_f32 = np.empty(0, dtype=np.float32)

    for r_i, p in enumerate(paths):
        run_id = p.stem
        tr0 = time.perf_counter()
        run = at_hand.pop() if r_i == 0 and at_hand else _load_run(p, n_threads)
        meta = run.metadata()
        run_fp, run_fp_h = _run_content_fingerprint(run, meta)
        ms_level = np.asarray(meta["ms_level"])
        rts = np.asarray(meta["rt_min"], dtype=np.float32)
        ms1_scans = np.flatnonzero(ms_level == 1).astype(np.int32)
        if ms1_scans.size > 1:
            ms1_rts_v = rts[ms1_scans]
            if bool(np.any(ms1_rts_v[1:] < ms1_rts_v[:-1]) or np.any(np.isnan(ms1_rts_v[:-1]) & ~np.isnan(ms1_rts_v[1:]))):
                ms1_scans = ms1_scans[np.argsort(ms1_rts_v, kind="mergesort")]
        ms2_scans = np.flatnonzero(ms_level == 2).astype(np.int32)
        rt_min_v = float(rts.min()) if rts.size else 0.0
        rt_max_v = float(rts.max()) if rts.size else 1.0
        offs_a = np.asarray(meta["offsets"])
        med_ms2_peaks = float(np.median(offs_a[ms2_scans + 1] - offs_a[ms2_scans])) if ms2_scans.size else 100.0
        # Exact Student-t(df=4) peak density p_t4(0) = 3/8 vs empirical Poisson MS2 peak density lambda_ppm:
        # f_t4(tau; sig) = (3/(8*sig)) * (1 + (tau/(2*sig))^2)^(-5/2) = lambda_ppm
        #   => tau* / sig = 2 * sqrt((3 / (8 * sig * lambda_ppm))^(2/5) - 1)
        _samp_mzs = []
        sampled_mobility: list[np.ndarray] = []
        if ms2_scans.size:
            for _si in _uniform_subsample(ms2_scans, 256):
                _smz, _ = run.spectrum_peaks(int(_si))
                if _smz.size:
                    _samp_mzs.append(_smz)
                    sampled_mobility.append(np.asarray(run.spectrum_mobility(int(_si))))
        if _samp_mzs:
            _all_smz = np.concatenate(_samp_mzs)
            _mz_lo, _mz_hi = float(np.percentile(_all_smz, 1)), float(np.percentile(_all_smz, 99))
            _mz_span_ppm = 1e6 * math.log(max(_mz_hi, _mz_lo + 1.0) / max(_mz_lo, 50.0))
        else:
            _mz_span_ppm = 1e6 * math.log(1800.0 / 150.0)
        ms2_lambda_ppm = (0.98 * max(1.0, med_ms2_peaks)) / max(1e5, _mz_span_ppm)

        # Group MS2 scans into deterministic isolation windows (0.1 Da key)
        lo_a = np.asarray(meta["iso_lower"])[ms2_scans]
        hi_a = np.asarray(meta["iso_upper"])[ms2_scans]
        win_keys = np.round(lo_a * 10.0).astype(np.int64) * 100000 + np.round(hi_a * 10.0).astype(np.int64)
        uniq_keys = np.unique(win_keys)
        raw_windows: list[tuple[float, float, np.ndarray]] = []
        for wk in uniq_keys:
            idx = ms2_scans[win_keys == wk]
            if idx.size < 3:
                continue
            idx = idx[np.argsort(rts[idx], kind="mergesort")]
            w_lo = float(np.median(meta["iso_lower"][idx]))
            w_hi = float(np.median(meta["iso_upper"][idx]))
            if w_hi <= w_lo:
                continue
            raw_windows.append((w_lo, w_hi, idx.astype(np.int32)))
        raw_windows.sort(key=lambda w: (w[0], w[1]))

        # Build disjoint m/z strips: only treat an overlap as staggered when it covers >= 25%
        # of the narrower enclosing window; narrow guard overlaps (e.g. 1 Da on 30 Da windows)
        # are split at their midpoint so precursors stay in the single window farthest from the edge.
        edges = sorted({round(v, 3) for w_lo, w_hi, _ in raw_windows for v in (w_lo, w_hi)})
        raw_pieces: list[tuple[float, float, tuple[int, ...]]] = []
        for s_lo, s_hi in zip(edges[:-1], edges[1:]):
            if s_hi - s_lo < 0.05:
                continue
            mid = 0.5 * (s_lo + s_hi)
            enc_ids = [wi for wi, (w_lo, w_hi, _) in enumerate(raw_windows) if w_lo <= mid < w_hi]
            if not enc_ids:
                continue
            if len(enc_ids) == 2:
                min_w = min(raw_windows[enc_ids[0]][1] - raw_windows[enc_ids[0]][0],
                            raw_windows[enc_ids[1]][1] - raw_windows[enc_ids[1]][0])
                if (s_hi - s_lo) < 0.25 * min_w:
                    raw_pieces.append((s_lo, mid, (enc_ids[0],)))
                    raw_pieces.append((mid, s_hi, (enc_ids[1],)))
                    continue
            raw_pieces.append((s_lo, s_hi, tuple(enc_ids)))
        # Coalesce adjacent pieces belonging to the exact same single enclosing window
        merged_pieces: list[tuple[float, float, tuple[int, ...]]] = []
        for s_lo, s_hi, eids in raw_pieces:
            if merged_pieces and len(eids) == 1 and merged_pieces[-1][2] == eids and abs(merged_pieces[-1][1] - s_lo) < 1e-4:
                merged_pieces[-1] = (merged_pieces[-1][0], s_hi, eids)
            else:
                merged_pieces.append((s_lo, s_hi, eids))
        strips: list[tuple[float, float, np.ndarray, np.ndarray]] = []
        for s_lo, s_hi, eids in merged_pieces:
            if len(eids) == 1:
                merged = raw_windows[eids[0]][2]
                par = np.zeros(merged.size, dtype=np.int8)
            else:
                enc = [raw_windows[wi][2] for wi in eids]
                merged = np.concatenate(enc)
                par = np.concatenate([np.full(e.size, ei & 1, dtype=np.int8) for ei, e in enumerate(enc)])
                ord_m = np.lexsort((merged, rts[merged]))
                merged = merged[ord_m]
                par = par[ord_m]
                if merged.size > 1:
                    keep_u = np.concatenate(([True], merged[1:] != merged[:-1]))
                    merged = merged[keep_u]
                    par = par[keep_u]
            if merged.size >= 3:
                strips.append((s_lo, s_hi, merged.astype(np.int32), par))
        mob, cells = None, None
        if run.has_mobility:
            mob = MobilityModel(library, pair_seqs, pair_cv_gid, float(run.mobility_peak))
            cells = Cells(lo_a, hi_a, np.asarray(meta["mobility_lo"])[ms2_scans], np.asarray(meta["mobility_hi"])[ms2_scans], ms2_scans, rts[ms2_scans])
            strips = [(lo, hi, sc, np.zeros(sc.size, dtype=np.int8)) for lo, hi, sc in zip(cells.lower.tolist(), cells.upper.tolist(), cells.scans)]

        # Assign each precursor to its OWN exact precursor_mz strip; retain a pair_id iff all its members fit.
        own_mz_all = library.precursor_mz
        win_precs: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in strips]
        s_lo_arr = np.array([s[0] for s in strips], dtype=np.float64) if strips else np.empty(0, dtype=np.float64)
        s_hi_arr = np.array([s[1] for s in strips], dtype=np.float64) if strips else np.empty(0, dtype=np.float64)
        if strips and own_mz_all.size > 0 and n_pairs_u > 0 and cells is None:
            sidx_p = np.searchsorted(s_lo_arr, own_mz_all, side="right") - 1
            valid_mask = (sidx_p >= 0) & (own_mz_all < s_hi_arr[np.maximum(0, sidx_p)])
            pair_cnt = np.bincount(library.pair_id[valid_mask], minlength=n_pairs_u)
            valid_mask = valid_mask & (pair_cnt[library.pair_id] == np.bincount(library.pair_id, minlength=n_pairs_u)[library.pair_id])
            valid_p = np.flatnonzero(valid_mask).astype(np.int32)
            if valid_p.size > 0:
                sv = sidx_p[valid_p]
                ord_v = np.lexsort((valid_p, sv))
                sv_s = sv[ord_v]
                vp_s = valid_p[ord_v]
                u_w, st_w, cnt_w = np.unique(sv_s, return_index=True, return_counts=True)
                for wi, st, cnt in zip(u_w.tolist(), st_w.tolist(), cnt_w.tolist()):
                    win_precs[wi] = vp_s[st : st + cnt]
                del sv, ord_v, sv_s, vp_s
            del valid_mask, valid_p, pair_cnt, sidx_p

        run_idx_cpp = ext.build_dia_run_index(
            run, ms1_scans, [s[2] for s in strips], [s[3] for s in strips], n_threads
        )
        # The strip index owns its spectra. Only phosphosite localization still uses the raw run.
        n_spec_run = int(run.n_spectra)
        if not pair_phos_info:
            run = None
            ext.give_back_memory()
        sp_lens = np.fromiter((wp.size for wp in win_precs), dtype=np.int64, count=len(win_precs))
        strip_prec_off = np.empty(len(win_precs) + 1, dtype=np.int64)
        strip_prec_off[0] = 0
        np.cumsum(sp_lens, out=strip_prec_off[1:])
        strip_prec_ids = np.concatenate(win_precs) if int(strip_prec_off[-1]) > 0 else np.empty(0, dtype=np.int32)
        del win_precs
        lib_pmz_c = np.ascontiguousarray(library.precursor_mz, dtype=np.float64)
        lib_z_c = np.ascontiguousarray(library.charge, dtype=np.int32)
        lib_foff_c = np.ascontiguousarray(library.frag_offsets, dtype=np.int64)
        lib_fmz_c = np.ascontiguousarray(library.frag_mz, dtype=np.float64)
        lib_fint_c = np.ascontiguousarray(library.frag_int, dtype=np.float32)
        lib_pid_c = np.ascontiguousarray(library.pair_id, dtype=np.int32)

        def _run_pass(
            ms2_tol_p: float, ms2_shift_p: float, ms1_tol_p: float, ms1_shift_p: float,
            sigma_sc_p: float, rt_lo_all: np.ndarray, rt_hi_all: np.ndarray, top_p: int,
            raw_pick_mix: float = 0.25, do_xby: bool = True, run_nnls: bool = False,
            pred_rt_all: np.ndarray | None = None, rt_sigma_p: float = 0.0,
            min_frag_hits: int = 3, ms1_sig_p: float = 5.0, ms2_sig_p: float = 2.0, promise: ext.Promise | None = None,
        ) -> dict[str, np.ndarray]:
            off_use, ids_use, window = strip_prec_off, strip_prec_ids, None
            if cells is not None and mob is not None:
                window = mob.window()
                off_use, ids_use = whole_pairs(*cells.assign(own_mz_all, window), library.pair_id, n_pairs_u)
            if ids_use.size == 0 or not strips:
                return {}
            sb_use = seq_buf_all if do_xby else empty_bytes
            so_use = seq_off_all if do_xby else empty_i32
            ux_use = use_xby_all if do_xby else np.empty(0, dtype=np.uint8)
            prt_use = np.ascontiguousarray(pred_rt_all, dtype=np.float32) if pred_rt_all is not None else empty_f32
            fi_use = lib_fint_c
            h = ext.score_dia_all_strips_packed(
                run_idx_cpp, off_use, ids_use,
                lib_pmz_c, lib_z_c,
                np.ascontiguousarray(rt_lo_all, dtype=np.float32),
                np.ascontiguousarray(rt_hi_all, dtype=np.float32),
                lib_foff_c, lib_fmz_c, fi_use,
                ms2_tol_p, ms2_shift_p, ms1_tol_p, ms1_shift_p,
                sigma_sc_p, top_p, n_threads, raw_pick_mix,
                lib_pid_c, sb_use, so_use, ux_use, run_nnls,
                prt_use, rt_sigma_p, min_frag_hits, ms1_sig_p, ms2_sig_p,
                *(_mobility_arguments(mob, window, library.n_prec)), promise=promise,
            )
            if cells is not None and window is None and h["prec_idx"].size > 0:
                h = one_list_per_entry(h, top_p)
            return h if h["prec_idx"].size > 0 else {}

        # Progressive multi-round Pass-1 calibration (30k -> 70k -> 110k pair-symmetric subsets,
        # fast 2-fold OOF IRLS anchor selection, shift-invariant Round 0, iterative tolerance tightening)
        n_pairs_lib = max(1, n_pairs_u)
        ms2_shift, ms2_sig, ms2_sig_wide, ms2_tol = 0.0, 2.5, 0.0, 20.0
        ms1_shift, ms1_sig, ms1_tol = 0.0, 5.0, 15.0
        sigma_sc = 1.8
        cycle = float(np.median([np.median(np.diff(rts[w_sc])) for _, _, w_sc, _ in strips if w_sc.size > 1] or [0.05]))
        rt_mod = _fit_dia_rt_model(np.array([]), np.array([]), rt_min_v, rt_max_v, finest=cycle)
        n_anch = 0
        cal_rounds_info: list[int] = []
        cal_seed_info: list[dict] = []
        pass2_seed_info: dict = {}

        def _update_cal(h_c: dict[str, np.ndarray], anch_c: np.ndarray, sig_used: float, prev_ms2_shift: float, prev_ms1_shift: float, tol_used: float, latch_wide: bool = True) -> None:
            nonlocal ms2_shift, ms2_sig, ms2_sig_wide, ms2_tol, ms1_shift, ms1_sig, ms1_tol, sigma_sc, rt_mod
            fp = h_c["frag_med_ppm"][anch_c].astype(np.float64)
            fp = fp[np.isfinite(fp)]
            if fp.size >= 15:
                d_shift = float(np.median(fp))
                ms2_shift = float(np.clip(prev_ms2_shift + d_shift, -50.0, 50.0))
                fm_ind = h_c["frag_mad_ppm"][anch_c].astype(np.float64)
                fm_ind = fm_ind[np.isfinite(fm_ind) & (fm_ind > 0.0)]
                sig_ind = float(np.median(fm_ind)) if fm_ind.size >= 15 else robust_mad(fp - d_shift, floor=2.0)
                if latch_wide and tol_used >= 20.0 and fp.size >= 40:
                    ms2_sig_wide = max(ms2_sig_wide, sig_ind)
                ms2_sig = max(1.8, sig_ind, ms2_sig_wide)
                crowd = ms2_lambda_ppm if mob is None else ms2_lambda_ppm * mob.share_seen(sampled_mobility)
                _tau_s = 2.0 * math.sqrt(max(0.0, (0.375 / max(1e-12, ms2_sig * crowd)) ** 0.4 - 1.0))
                ms2_tol = float(np.clip(_tau_s * ms2_sig, 8.5, 35.0))
            mp = h_c["ms1_ppm"][anch_c].astype(np.float64)
            mp = mp[np.isfinite(mp) & (h_c["ms1_area"][anch_c] > 0.0)]
            if mp.size >= 15:
                d_m1 = float(np.median(mp))
                ms1_shift = float(np.clip(prev_ms1_shift + d_m1, -50.0, 50.0))
                ms1_sig = robust_mad(mp - d_m1, floor=0.8)
                ms1_tol = float(np.clip(5.0 * ms1_sig, 5.0, 25.0))
            fw = h_c["fwhm_scans"][anch_c].astype(np.float64)
            fw = fw[np.isfinite(fw) & (fw > 0.0)]
            if fw.size >= 15:
                # Deconvolve sqrt-intensity matched-filter broadening (sig_sq = sqrt(2) * sig_lin)
                sig_sm_sq = float(np.median(fw)) / 2.35482
                sig_true_sq = float(np.sqrt(max(1.0, sig_sm_sq * sig_sm_sq - 1.6 * sig_used * sig_used)))
                sigma_sc = float(np.clip(sig_true_sq / 1.4142135623730951, 1.0, 12.0))
            apids = library.pair_id[h_c["prec_idx"][anch_c]]
            rt_new = _fit_dia_rt_model(pair_irt[apids], h_c["rt_apex"][anch_c].astype(np.float64), rt_min_v, rt_max_v, pair_rt_feats[apids], cycle)
            if rt_new.valid:
                rt_mod = rt_new

        cal_schedule = (
            (30000, 30.0, 25.0, 1.5, 7.0, True),
            (70000, 30.0, 25.0, 1.5, 7.0, False),
            (110000, 16.0, 10.0, 1.8, 5.5, False),
        )
        # What the direct search found, target or decoy, calibrates best; without one, evenly spaced pairs do.
        _direct_r = None if library.direct is None else library.direct.get(run_fp)
        cal_rank = _direct_r.pair_rank(library.pair_id, n_pairs_u) if _direct_r is not None else None
        if _direct_r is not None and _direct_r.sure.size >= 20:
            # Strictly 3-fold OOF Round-0 RT model by peptide family so no target family's own direct minute scores that family.
            seen = library.pair_id[_direct_r.sure]
            pf_all = _family_folds(pair_cv_gid, 3)
            pf_seen = pf_all[seen]
            f_mods = [
                _fit_dia_rt_model(pair_irt[seen[pf_seen != f]], _direct_r.sure_minute[pf_seen != f], rt_min_v, rt_max_v, pair_rt_feats[seen[pf_seen != f]], cycle)
                for f in range(3)
            ]
            if all(fm.valid for fm in f_mods):
                class _OOFDiaRTModel:
                    valid = True
                    sigma_rt = float(np.median([fm.sigma_rt for fm in f_mods]))
                    def predict_pairs(self, irt_arr, rt_feats_arr, indices=None, n_threads=1):
                        out_p = np.empty(len(irt_arr), dtype=np.float64)
                        if indices is None:
                            pf_sub = pf_all[library.pair_id] if (has_distinct_decoy_irt and len(irt_arr) == library.pair_id.size) else pf_all
                        else:
                            pf_sub = pf_all[library.pair_id[indices]] if has_distinct_decoy_irt else pf_all[indices]
                        for f, fm in enumerate(f_mods):
                            mk = pf_sub == f
                            if mk.any():
                                sub_idx = np.flatnonzero(mk).astype(np.int64) if indices is None else np.asarray(indices[mk], dtype=np.int64)
                                out_p[mk] = fm.predict_pairs(irt_arr[mk], rt_feats_arr, indices=sub_idx, n_threads=n_threads)
                        return out_p
                    def window_pairs(self, irt_arr, rt_feats_arr, n_sigma=5.0, n_threads=1, peak=0.0):
                        pred = self.predict_pairs(irt_arr, rt_feats_arr, n_threads=n_threads)
                        pf_sub = pf_all[library.pair_id] if (has_distinct_decoy_irt and len(irt_arr) == library.pair_id.size) else pf_all
                        lo_p = np.empty(len(irt_arr), dtype=np.float32)
                        hi_p = np.empty(len(irt_arr), dtype=np.float32)
                        for f, fm in enumerate(f_mods):
                            mk = pf_sub == f
                            if mk.any():
                                half = max(n_sigma * peak, n_sigma * fm.sigma_rt, fm.tail_half_min)
                                lo_p[mk] = np.clip(pred[mk] - half, fm.base.rt_min, fm.base.rt_max).astype(np.float32)
                                hi_p[mk] = np.clip(pred[mk] + half, fm.base.rt_min, fm.base.rt_max).astype(np.float32)
                        return lo_p, hi_p
                rt_mod = _OOFDiaRTModel()
        for c_rd, (n_cal_tgt, def_ms2, def_ms1, def_sig, n_sig_rt, sh_inv) in enumerate(cal_schedule):
            if c_rd == 2 and n_anch >= 1000:
                break
            if n_pairs_u == 0:
                break
            cal_stride = max(1, n_pairs_lib // n_cal_tgt)
            cal_mask = (library.pair_id % cal_stride) == 0 if cal_rank is None else cal_rank[library.pair_id] < n_cal_tgt
            use_rt_win = (n_sig_rt > 0.0 and rt_mod.valid)
            if use_rt_win:
                if has_distinct_decoy_irt:
                    rlo_all_c, rhi_all_c = rt_mod.window_pairs(library.irt, prec_rt_feats, n_sigma=n_sig_rt, peak=math.sqrt(2.0) * sigma_sc * cycle)
                    rlo_c = np.where(cal_mask, rlo_all_c, rt_max_v + 1.0).astype(np.float32)
                    rhi_c = np.where(cal_mask, rhi_all_c, rt_min_v - 1.0).astype(np.float32)
                    del rlo_all_c, rhi_all_c
                else:
                    p_rlo_c, p_rhi_c = rt_mod.window_pairs(pair_irt, pair_rt_feats, n_sigma=n_sig_rt, peak=math.sqrt(2.0) * sigma_sc * cycle)
                    rlo_c = np.where(cal_mask, p_rlo_c[library.pair_id], rt_max_v + 1.0).astype(np.float32)
                    rhi_c = np.where(cal_mask, p_rhi_c[library.pair_id], rt_min_v - 1.0).astype(np.float32)
                    del p_rlo_c, p_rhi_c
            else:
                rlo_c = np.where(cal_mask, rt_min_v, rt_max_v + 1.0).astype(np.float32)
                rhi_c = np.where(cal_mask, rt_max_v, rt_min_v - 1.0).astype(np.float32)
            if c_rd == 0:
                t_m2, s_m2, t_m1, s_m1, sig_u, ms1_su = def_ms2, 0.0, def_ms1, 0.0, def_sig, 5.0
            elif n_anch >= 20:
                t_m2 = float(np.clip(ms2_tol, 8.5, 35.0))
                s_m2 = ms2_shift
                t_m1 = float(np.clip(ms1_tol * (1.15 if c_rd == 1 else 1.0), 5.0, 25.0))
                s_m1 = ms1_shift
                sig_u = sigma_sc
                ms1_su = ms1_sig
            else:
                t_m2, s_m2, t_m1, s_m1, sig_u, ms1_su = def_ms2, 0.0, def_ms1, 0.0, def_sig, 5.0
            hc = _run_pass(t_m2, s_m2, t_m1, s_m1, sig_u, rlo_c, rhi_c, 1 if use_rt_win else 3,
                           raw_pick_mix=0.25, do_xby=False, run_nnls=False, ms1_sig_p=ms1_su)
            del cal_mask, rlo_c, rhi_c
            if not hc:
                cal_rounds_info.append(0)
                continue
            pidx_c1 = hc["prec_idx"].astype(np.int64)
            ist_c1 = library.decoy_rank[pidx_c1] == 0
            pid_c1 = library.pair_id[pidx_c1].astype(np.int64)
            rt_z_c1 = None
            if rt_mod.valid:
                if has_distinct_decoy_irt:
                    up_c, inv_c = np.unique(pidx_c1, return_inverse=True)
                    pr_c = rt_mod.predict_pairs(library.irt[up_c], prec_rt_feats, indices=up_c)
                else:
                    up_c, inv_c = np.unique(pid_c1, return_inverse=True)
                    pr_c = rt_mod.predict_pairs(pair_irt[up_c], pair_rt_feats, indices=up_c)
                rt_z_c1 = np.abs(hc["rt_apex"].astype(np.float64) - pr_c[inv_c]) / rt_mod.sigma_rt
                del pr_c, inv_c, up_c
            _slog: dict = {}
            anch_c = _fast_pass1_oof_anchors(hc, feat_names, ist_c1, pid_c1, pidx_c1, m, n_threads,
                                             rt_z1=rt_z_c1, shift_invariant=(sh_inv or n_anch < 20), seed_log=_slog)
            cal_seed_info.append(_slog)
            na_c = int(anch_c.sum())
            cal_rounds_info.append(na_c)
            if na_c >= 20:
                n_anch = na_c
                if mob is not None:
                    mob.learn(pidx_c1[anch_c], hc["mobility"][anch_c])
                _update_cal(hc, anch_c, sig_u, s_m2, s_m1, t_m2, latch_wide=(c_rd > 0))
            del hc
            del anch_c, pidx_c1, pid_c1, ist_c1, rt_z_c1
        gc.collect()
        ext.give_back_memory()

        # Pass 2: calibrated RT window, complementary b/y scoring, & RT-adjusted chimeric NNLS + competition (top 3 peaks)
        if n_pairs_u > 0:
            if has_distinct_decoy_irt:
                rt_lo_2, rt_hi_2 = rt_mod.window_pairs(library.irt, prec_rt_feats, n_sigma=5.0, n_threads=n_threads, peak=math.sqrt(2.0) * sigma_sc * cycle)
                if rt_mod.valid:
                    pred_rt_2 = rt_mod.predict_pairs(library.irt, prec_rt_feats, n_threads=n_threads).astype(np.float32)
                    rt_sig_2 = float(rt_mod.sigma_rt)
                else:
                    pred_rt_2 = None
                    rt_sig_2 = 0.0
            else:
                p_rlo, p_rhi = rt_mod.window_pairs(pair_irt, pair_rt_feats, n_sigma=5.0, peak=math.sqrt(2.0) * sigma_sc * cycle)
                rt_lo_2 = p_rlo[library.pair_id]
                rt_hi_2 = p_rhi[library.pair_id]
                del p_rlo, p_rhi
                if rt_mod.valid:
                    p_pred = rt_mod.predict_pairs(pair_irt, pair_rt_feats).astype(np.float32)
                    pred_rt_2 = p_pred[library.pair_id]
                    del p_pred
                    rt_sig_2 = float(rt_mod.sigma_rt)
                else:
                    pred_rt_2 = None
                    rt_sig_2 = 0.0
        else:
            rt_lo_2 = empty_f32
            rt_hi_2 = empty_f32
            pred_rt_2 = None
            rt_sig_2 = 0.0

        def extract(lo: np.ndarray, hi: np.ndarray, top_p: int, run_nnls: bool, promise: ext.Promise | None) -> dict[str, np.ndarray]:
            """Candidate peaks of all precursors between their minutes `lo` and `hi`, with everything that the calibration has taught."""
            return _run_pass(ms2_tol, ms2_shift, ms1_tol, ms1_shift, sigma_sc, lo, hi, top_p, raw_pick_mix=0.25, do_xby=True, run_nnls=run_nnls,
                             pred_rt_all=pred_rt_2, rt_sigma_p=rt_sig_2, ms1_sig_p=ms1_sig, ms2_sig_p=ms2_sig, promise=promise)

        def judge_peaks(h: dict[str, np.ndarray], fold_train_out: list[tuple[np.ndarray, np.ndarray]] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], np.ndarray, np.ndarray]:
            """The best candidate of every precursor in `h` (see `_dia_group_cv_rescore_and_pick`), the first score of all candidates and their gaps."""
            at, x = h["prec_idx"], h["X_base"]
            pair, entity = library.pair_id[at].astype(np.int64), at.astype(np.int64)
            minute, width = h["rt_apex"].astype(np.float64), h["fwhm_scans"].astype(np.float64)
            first = h["rank_score"].astype(np.float64, copy=False)
            together = x[:, feat_names.index("lib_cos_coel")].astype(np.float64) * x[:, feat_names.index("coel_p_wmean")].astype(np.float64)
            if pred_rt_2 is not None:
                late = 1.027660372822083 * np.abs(minute - pred_rt_2[at].astype(np.float64)) / rt_sig_2
                together -= (robust_mad(together, floor=1e-4) / robust_mad(first, floor=0.1)) * late
                first = first - late
            gap = _delta_rank_peak_contiguous(first, entity)
            return (*_dia_group_cv_rescore_and_pick(
                x, gap, feat_names, h["is_staggered"].astype(bool), first, library.decoy_rank[at] == 0, pair, entity, h["peak_rank"], minute, width,
                library.irt if has_distinct_decoy_irt else pair_irt,
                prec_rt_feats if has_distinct_decoy_irt and prec_rt_feats is not None else pair_rt_feats,
                (rt_min_v, rt_max_v, cycle), rt_mod, float(sigma_sc * 1.4142135623730951 * 2.35482), m, n_threads,
                cv_group_id=pair_cv_gid[pair], rt_key=entity if has_distinct_decoy_irt else None, contiguous_entities=True,
                alt_base_score=together, alt_delta_rank_peak=_delta_rank_peak_contiguous(together, entity),
                more=_side_by_side(None if _direct_r is None else _direct_r.columns(at, minute, width * cycle), None if mob is None else mob.evidence(at, h["mobility"])),
                fold_train_out=fold_train_out,
            ), first, gap)

        def pilot() -> tuple[ext.Promise | None, int]:
            """Which candidates are worth keeping, and how many of a precursor are worth a look, learned strictly fold-isolated from a part of the peptide families."""
            with np.errstate(over="ignore"):
                lot = (pair_cv_gid * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(44)
            mine = (lot < np.uint64(math.ceil(2.0 ** 20 * min(1.0, _PILOT_PAIRS / n_pairs_u))))[library.pair_id]
            h = extract(np.where(mine, rt_lo_2, np.float32(rt_max_v + 1.0)), np.where(mine, rt_hi_2, np.float32(rt_min_v - 1.0)), _PILOT_PEAKS, False, None)
            if not h:
                return None, 3
            fold_train: list[tuple[np.ndarray, np.ndarray]] = []
            best, score, _, told, *_ = judge_peaks(h, fold_train_out=fold_train)
            if not told["used_rescoring"] or len(fold_train) != 3:
                return None, 3
            pair = library.pair_id[h["prec_idx"]]
            is_t = library.decoy_rank[h["prec_idx"][best]] == 0
            q, won = _fast_mk_qvalues(score, is_t, pair[best].astype(np.int64), m, n_pairs_u)
            fold = _family_folds(pair_cv_gid, 3)
            right = best[won & is_t & (q <= 0.01)]
            if right.size == 0:
                return None, 3
            within = np.cumsum(np.bincount(h["peak_rank"][right], minlength=_PILOT_PEAKS))
            return (
                learn_promise(
                    h["X_base"], np.array([look_of(c) for c in feat_names]), right, best[~is_t],
                    fold[pair], fold[library.pair_id].astype(np.uint8), _GIVEN_UP[0], n_threads,
                    per_fold=fold_train,
                ),
                max(3, 1 + int(np.searchsorted(within, (1.0 - _BEYOND) * within[-1]))),       # its right peaks are the clear ones, which are first more often
            )

        t_p2 = time.perf_counter()
        promise, n_candidates = pilot() if n_pairs_u > 0 else (None, 3)
        gc.collect()
        ext.give_back_memory()
        t_pilot = time.perf_counter() - t_p2
        h2 = extract(rt_lo_2, rt_hi_2, n_candidates, True, promise)
        t_extract = time.perf_counter() - t_p2
        searched_r = np.full(n_pairs_u, cells is not None)
        searched_r[library.pair_id[strip_prec_ids]] = True
        del rt_lo_2, rt_hi_2, run_idx_cpp, strip_prec_ids

        strip_dts = [float(np.median(np.diff(rts[w_sc]))) for _, _, w_sc, _ in strips if w_sc.size > 1]
        strip_dts = [d for d in strip_dts if d > 0.0]
        med_dt_r = float(np.median(strip_dts)) if strip_dts else 0.05
        rt_tol_comp_r = max(0.05, 1.5 * max(0.02, sigma_sc * med_dt_r))
        n_peaks_r = int(h2["prec_idx"].size) if h2 else 0
        win_part_r: dict[str, np.ndarray] | None = None
        rdiag_r: dict[str, Any] | None = None
        if h2 and n_peaks_r > 0:
            pidx2 = h2["prec_idx"]
            dr2 = library.decoy_rank[pidx2]
            ist2 = dr2 == 0
            rt2 = h2["rt_apex"].astype(np.float64)
            fw2 = h2["fwhm_scans"].astype(np.float64)
            pass2_seed_info = {"mode": "dual_union_infold"}
            chosen_r, sc_r, rtz_r, rdiag_r, base_s2, drp2 = judge_peaks(h2)
            if library.displaced is not None and library.stratum is not None and _direct_r is not None:
                won = pidx2[chosen_r]
                sc_r = look_again_at_modified(
                    sc_r, ist2[chosen_r], library.stratum[won], pair_cv_gid[library.pair_id[won]], np.where(library.displaced[won], 0, dr2[chosen_r]), rt2[chosen_r], rtz_r,
                    library.charge[won], seq_off_all[won + 1] - seq_off_all[won],
                    np.column_stack([
                        own_ion_columns(library, won, h2["frag_areas"][chosen_r]), _direct_r.columns(won, rt2[chosen_r], fw2[chosen_r] * cycle),
                        h2["X_base"][np.ix_(chosen_r, [j for j, c in enumerate(feat_names) if "ms1" in c])],
                    ]), n_threads,
                )
            pidx_ch = pidx2[chosen_r]
            sc_r = _compete_dia_fragments(
                sc_r, pidx_ch, library.pair_id[pidx_ch].astype(np.int32), dr2[chosen_r],
                np.zeros(chosen_r.size, dtype=np.int32),
                h2["rt_apex"][chosen_r], h2["frag_areas"][chosen_r],
                library, [float(ms2_tol)], [rt_tol_comp_r], [s_lo_arr],
                n_threads=n_threads,
                strip=(h2["strip"][chosen_r] if mob is not None else None),
                mobility=(h2["mobility"][chosen_r, 0] if mob is not None else None),
                run_mobility_tol=[np.inf if mob is None else 3.0 * math.sqrt(2.0) * mob.scatter],
            )
            sc_r = np.asarray(sc_r, dtype=np.float64)
            # What has no chance is not carried on. Where a run has too little to learn from (a blank one, say), the scores are no odds, but what so many decoys outdo could not be called.
            if rdiag_r["used_rescoring"]:
                q_r, won_r = _fast_mk_qvalues(sc_r, ist2[chosen_r], library.pair_id[pidx2[chosen_r]].astype(np.int64), m, n_pairs_u)
                least = least_worth(sc_r, sc_r, max(1, int((won_r & ist2[chosen_r] & (q_r <= 0.01)).sum())), _GIVEN_UP[1])
            else:
                least = -np.partition(-sc_r[~ist2[chosen_r]], _OUTDONE)[_OUTDONE] if int((~ist2[chosen_r]).sum()) > _OUTDONE else -np.inf
            worth = np.flatnonzero(sc_r >= least)
            chosen_r, sc_r, rtz_r = chosen_r[worth], sc_r[worth], rtz_r[worth]
            del dr2, ist2, rt2, fw2
            # Keep only the single winning peak per precursor for this run (frees rejected peaks immediately!)
            if chosen_r.size > 0:
                win_part_r = _winner_rows(h2, chosen_r, r_i, rtz_r, base_s2[chosen_r], sc_r, drp2[chosen_r], mob is not None)
                strip_r = h2["strip"][chosen_r] if mob is not None else None
            del h2, base_s2, drp2
            del chosen_r, pidx2, sc_r, rtz_r

        elapsed_r = time.perf_counter() - tr0
        cal_entry = {
            "n_windows": len(strips),
            "n_anchors": n_anch,
            "cal_round_anchors": cal_rounds_info,
            "pass1_seed_selection": cal_seed_info,
            "pass2_seed_selection": pass2_seed_info,
            "ms2_shift_ppm": round(ms2_shift, 3),
            "ms2_sigma_ppm": round(ms2_sig, 3),
            "ms2_tol_ppm": round(ms2_tol, 3),
            "ms1_shift_ppm": round(ms1_shift, 3),
            "ms1_tol_ppm": round(ms1_tol, 3),
            "sigma_scans": round(sigma_sc, 3),
            "mobility": None if mob is None else mob.info(),
            "rt_sigma_min": round(float(rt_mod.sigma_rt), 4),
            "rt_ridge_used": bool(rt_mod.beta is not None),
            "rt_model_valid": bool(rt_mod.valid),
            "n_peaks_pass2": n_peaks_r,
            "pass2_extract_s": round(t_extract, 3),
            "pilot_s": round(t_pilot, 3),
            "least_evidence_kept": None if promise is None else [[round(b, 2) for b in judge] for judge in promise.least],
            "n_candidates": n_candidates,
            "n_precursors_kept": 0 if win_part_r is None else int(win_part_r["prec_idx"].size),
            "wall_s": round(elapsed_r, 3),
        }
        meta_entry = {
            "run_id": run_id,
            "file": p.name,
            "mode": "dia",
            "n_spectra": n_spec_run,
            "ms1_ppm_mad": float(ms1_sig),
            "ms2_ppm_mad": float(ms2_sig),
            "rt_fwhm_scans": float(sigma_sc * 2.35482),
        }
        raw_ptm_r: list[dict[str, Any]] = []
        if pair_phos_info and win_part_r is not None:
            wp_pidx = win_part_r["prec_idx"]
            wp_pid = library.pair_id[wp_pidx].astype(np.int64)
            wp_dr = library.decoy_rank[wp_pidx]
            wp_ist = wp_dr == 0
            wp_sc = win_part_r["score"]
            wp_ap = win_part_r["apex_scan_idx"]
            _st_r = library.stratum[wp_pidx] if library.stratum is not None else None
            sq_init_r, _, _ = subgroup_calibrated_collapse_and_fdr(wp_sc, wp_ist, wp_pid, wp_pidx.astype(np.int64), m, _st_r)
            wrong_r = match_error(wp_sc, wp_ist, m)
            ms1_ppm_r = np.where(win_part_r["ms1_area"] > 0.0, win_part_r["ms1_ppm"].astype(np.float64), np.nan)
            scan_nums_r = np.asarray(meta["scan_num"])
            n_spec_r = int(run.n_spectra)
            best_by_key: dict[tuple[Any, ...], tuple[float, str, dict[str, Any], int]] = {}
            for j in np.flatnonzero(wp_ist).tolist():
                pi_v = int(wp_pidx[j])
                pid_v = int(wp_pid[j])
                pinfo = pair_phos_info.get(pid_v)
                if pinfo is None:
                    continue
                s_ap = int(wp_ap[j])
                if s_ap < 0 or s_ap >= n_spec_r:
                    continue
                kp, fp_l, fm_l, _ = pinfo
                seq_v = library.pep_seq[pi_v]
                z_v = int(library.charge[pi_v])
                ms_v = library.mod_seq[pi_v]
                sc_v = float(wp_sc[j])
                dkey = (s_ap, seq_v, z_v, kp, tuple(fp_l), tuple(round(x, 4) for x in fm_l))
                prev = best_by_key.get(dkey)
                if prev is not None and (prev[0] > sc_v or (prev[0] == sc_v and prev[1] <= ms_v)):
                    continue
                req_j = {
                    "run_id": run_id,
                    "prec_idx": pi_v,
                    "prec_mz": float(library.precursor_mz[pi_v]),
                    "spec_idx": s_ap,
                    "scan_num": int(scan_nums_r[s_ap]),
                    "sequence": seq_v,
                    "mod_sequence": ms_v,
                    "proteins": library.proteins[pi_v],
                    "is_target": True,
                    "pair_id": pid_v,
                    "decoy_rank": 0,
                    "charge": z_v,
                    "rt_apex": float(win_part_r["rt_apex"][j]),
                    "k_phospho": kp,
                    "fixed_var_pos": fp_l,
                    "fixed_var_mass": fm_l,
                    "base_score": float(win_part_r["base_score"][j]),
                }
                best_by_key[dkey] = (sc_v, ms_v, req_j, j)
            if best_by_key:
                items_p = sorted(best_by_key.values(), key=lambda x: (x[2]["spec_idx"], x[2]["sequence"], x[2]["charge"], x[1]))
                reqs_d = [it[2] for it in items_p]
                at_d = np.array([it[3] for it in items_p], dtype=np.int64)
                # Chromatographic XIC co-elution weighting across calibrated apex window (isomer-blind!)
                _hw_ptm = max(2, min(5, int(math.ceil(2.0 * max(1.0, float(sigma_sc))))))
                _win_sc_l = [w_sc.astype(np.int32).tolist() for _, _, w_sc, _ in strips]
                _win_sc_sets = [set(ws) for ws in _win_sc_l]
                _req_widx: list[int] = []
                for _rq in reqs_d:
                    _pmz_q = float(_rq["prec_mz"])
                    _sp_q = int(_rq["spec_idx"])
                    _w_best = -1
                    _best_mid = 1e18
                    for _wi_q, (_wlo_q, _whi_q, _, _) in enumerate(strips):
                        if float(_wlo_q) <= _pmz_q <= float(_whi_q) and _sp_q in _win_sc_sets[_wi_q]:
                            _d_mid = abs(_pmz_q - 0.5 * (float(_wlo_q) + float(_whi_q)))
                            if _d_mid < _best_mid:
                                _best_mid = _d_mid
                                _w_best = _wi_q
                    _req_widx.append(_w_best)
                _xic_run = ext.build_xic_filtered_dia_ptm_run(
                    run,
                    [int(r["spec_idx"]) for r in reqs_d],
                    [str(r["sequence"]) for r in reqs_d],
                    [int(r["charge"]) for r in reqs_d],
                    [int(r["k_phospho"]) for r in reqs_d],
                    [[int(x) for x in r["fixed_var_pos"]] for r in reqs_d],
                    [[float(x) for x in r["fixed_var_mass"]] for r in reqs_d],
                    _req_widx,
                    _win_sc_l,
                    float(ms2_tol), float(ms2_shift), int(_hw_ptm),
                    bool(pala_req), bool(carbam_req), int(n_threads),
                )
                raw_ptm_r, cal_entry["sites"] = _place_dia_phosphates(
                    _xic_run, reqs_d, wp_sc[at_d].astype(np.float64), sq_init_r[at_d] <= 0.01, wrong_r[at_d], pair_cv_gid[wp_pid[at_d]], ms1_ppm_r[at_d], float(ms1_tol),
                    win_part_r["rt_apex"][at_d] / cycle, win_part_r["fwhm_scans"][at_d], ext.ResidueMasses(carbam_req), ext.FragmentTolerance(float(ms2_tol), 0.0015, float(ms2_shift), 0.0), pala_req, n_threads,
                )
        by_peptide_r, prior_r, at_large_r = None, None, -math.inf
        if win_part_r is not None:
            # Shared-fragment competition already ran on the untruncated run scores right before Stage-2 pruning.
            pair, rank, peptide, fits = of_rows(win_part_r["prec_idx"])
            win_part_r["standing"] = win_part_r["score"]
            if len(paths) >= 2:
                teach = slice(None) if fits is None else fits
                has_signal = bool(rdiag_r.get("used_rescoring", False)) or int(_mk_eb_positives(win_part_r["score"][teach], (rank == 0)[teach], pair[teach], m, n_pairs_u).size) >= 32
                odds = MatchOdds(win_part_r["score"][teach], (rank == 0)[teach], peptide[teach], space, m, True, n_threads) if has_signal else None
                prior_r = None if odds is None else odds.info
                # `standing` is comparable between runs: the log odds that a peak is right, before its proteins are asked. `ratio` is what the peak itself says.
                if odds is None or odds.log_odds is None:  # uncalibrated/blank run: keep OOF empirical log-ratio so valid sparse/clean runs stay ordered while blanks sit at -log(m*n_searched)
                    prior_blank = -math.log(max(1.0, float(m) * float(max(1, space.n_searched))))
                    st_r = _odds_without_a_law(win_part_r["score"], rank == 0, pair, space.n_searched, m)
                    win_part_r["ratio"], win_part_r["standing"] = st_r - prior_blank, st_r
                    at_large_r = prior_blank
                else:
                    win_part_r["ratio"], by_peptide_r = odds(win_part_r["score"], peptide) - odds.log_odds[peptide], odds.log_odds.astype(np.float32)
                    win_part_r["standing"] = win_part_r["ratio"] + odds.at_large
                    at_large_r = float(odds.at_large)
            del pair, rank, peptide, fits
        if mob is not None:
            mob.finish()
        dia_runs.append({
            "fp": run_fp, "name": p.name, "path_str": str(p), "path": p, "fp_h": run_fp_h, "run_id": run_id,
            "win": win_part_r, "rdiag": rdiag_r, "meta": meta_entry, "cal": cal_entry, "ptm": raw_ptm_r, "by_peptide": by_peptide_r, "prior": prior_r, "at_large": at_large_r, "rt_tol_comp": rt_tol_comp_r,
            "cycle": cycle, "reach": rt_tol_comp_r, "searched": np.packbits(searched_r), "strips": strips if len(paths) >= 2 else None,
            "ms1_scans": ms1_scans if len(paths) >= 2 else None,
            "mobility": mob, "cells": cells if len(paths) >= 2 else None,
            "cal_params": (
                float(ms2_tol), float(ms2_shift), float(ms1_tol), float(ms1_shift),
                float(sigma_sc), float(ms1_sig), float(ms2_sig), float(rt_min_v), float(rt_max_v),
            ),
        })
        del run

    del pair_rt_feats, prec_rt_feats, pair_irt

    # Order runs strictly by spectrum-content fingerprint (filename only breaks byte-identical ties)
    dia_runs.sort(key=lambda r: (r["fp"], r["name"], r["path_str"]))
    run_ids = [rec["run_id"] for rec in dia_runs]
    run_meta_rows = [rec["meta"] for rec in dia_runs]
    cal_diags: dict[str, Any] = {rec["run_id"]: rec["cal"] for rec in dia_runs}
    res_diags_all = [rec["rdiag"] for rec in dia_runs if rec["rdiag"] is not None]
    ptm_rows_dia: list[dict[str, Any]] = []
    for canon_ri, rec_r in enumerate(dia_runs):
        canon_tag = f"{canon_ri:08d}"
        for pr in rec_r["ptm"] or []:
            pr["row"]["_orig_run_id"] = rec_r["run_id"]
            pr["row"]["_canon_ri"] = canon_ri
            pr["row"]["run_id"] = canon_tag
            ptm_rows_dia.append(pr)
    shown = next((rec["win"] for rec in dia_runs if rec["win"] is not None), None)
    if shown is None:
        return _empty_result("dia", run_meta_rows, {"calibration": cal_diags}, design=design)
    for rec_r in dia_runs:
        if rec_r["win"] is None:
            rec_r["win"] = {k: v[:0] for k, v in shown.items()}
    del shown

    # The list of the whole experiment: every precursor at its best over all runs. A second look adds nothing to it, so it is made now.
    n_prec, several = int(library.n_prec), len(dia_runs) >= 2
    best, best_run = np.full(n_prec, -np.inf), np.full(n_prec, -1, dtype=np.int32)
    for r, rec_r in enumerate(dia_runs):
        e, standing = rec_r["win"]["prec_idx"], rec_r["win"]["standing"]
        better = (best_run[e] < 0) | (standing > best[e])
        best[e[better]], best_run[e[better]] = standing[better], r
    entry = np.concatenate([rec_r["win"]["prec_idx"][best_run[rec_r["win"]["prec_idx"]] == r] for r, rec_r in enumerate(dia_runs)])
    own_best, entry_key = best[entry], entry.astype(np.int64)
    del best
    pair, rank, peptide, fits = of_rows(entry)
    is_t = rank == 0
    # What the other peptides of its proteins say joins the evidence that a precursor has from all runs.
    once = np.flatnonzero(_fast_collapse_and_fdr(own_best, is_t, pair, entry_key, m, n_prec, n_pairs_u)[1])
    once = once if fits is None else once[fits[once]]
    odds = MatchOdds(own_best[once], is_t[once], peptide[once], space, m, True, n_threads)
    all_told = odds(own_best, peptide)
    prior_diag: dict[str, Any] = {**{rec["run_id"]: rec["prior"] for rec in dia_runs if rec["prior"] is not None}, "experiment": odds.info}

    # Precursor-level Multi-Knockoff+ q-values (compete within pair_id)
    stratum = library.stratum[entry] if library.stratum is not None else None
    semi = (stratum >> 24) if stratum is not None else None
    if stratum is None or np.unique(stratum).size <= 1:
        q_x = _fast_collapse_and_fdr(all_told, is_t, pair, entry_key, m, n_prec, n_pairs_u)[0]
    else:
        by_group = stratified_collapse_and_fdr if library.displaced is not None else subgroup_calibrated_collapse_and_fdr
        q_x = by_group(all_told, is_t, pair, entry_key, m, stratum)[0]
    precursor_q = np.ones(n_prec)
    precursor_q[entry] = q_x

    # Peptide-level & picked protein-group FDR. Decoys that keep the peptide of their target test its modification or its charge; about peptides and proteins they say nothing.
    of_pep = np.arange(entry.size) if fits is None else np.flatnonzero(fits)
    cell = peptide[of_pep] * (m + 1) + rank[of_pep].astype(np.int64)
    q_pep, best_of_peptide = _fast_collapse_and_fdr(all_told[of_pep], is_t[of_pep], peptide[of_pep], cell, m, n_il * (m + 1), n_il)
    if semi is not None and np.unique(semi).size > 1:
        q_pep = np.maximum(q_pep, stratified_collapse_and_fdr(all_told[of_pep], is_t[of_pep], peptide[of_pep], cell, m, semi[of_pep])[0])
    peptide_q, for_peptides = np.ones(n_prec), np.zeros(n_prec, dtype=bool)
    peptide_q[entry[of_pep]] = q_pep
    for_peptides[entry[of_pep[np.flatnonzero(best_of_peptide)]]] = True
    # Proteins rest on what the peptides show by themselves: their prior came from the proteins.
    alone = of_pep[np.flatnonzero(_fast_collapse_and_fdr(own_best[of_pep], is_t[of_pep], peptide[of_pep], cell, m, n_il * (m + 1), n_il)[1])]
    groups = infer_protein_groups(own_best[alone], rank[alone].astype(np.int32), peptide[alone].astype(np.int32), off_p, ids_p_arr, all_prots, m, n_threads, complete=True)
    proteins = groups.table
    # Text and q-value of every peptide with every decoy rank. A peptide without a group (the library names no protein for it) keeps the library's protein text.
    every = np.repeat(np.arange(n_il, dtype=np.int64), m + 1), np.tile(np.arange(m + 1, dtype=np.int64), n_il)
    protein_q = groups.q_of(*every)
    own_text = [""] * n_il
    for op_k, ti_k in zip(peptide_of.tolist(), t_lib_idx[pairs].tolist()):
        own_text[op_k] = own_text[op_k] or library.proteins[ti_k]
    group_text = _build_pa_large_str(groups.name_of(*every, [t if r == 0 else f"DECOY_{r}|{t}" for t in own_text for r in range(m + 1)]))
    del every, own_text, is_t, pair, rank, fits, of_pep, cell

    # What the runs say about each other.
    runs_diag: dict[str, Any] = {"n_runs": len(run_ids)}
    silent = -math.log(max(1.0, space.n_searched))          # log odds of a peptide in a run that teaches nothing about proteins

    def of_protein(rec: dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
        by_peptide = rec["by_peptide"]
        return lambda pair: np.full(pair.size, silent) if by_peptide is None else by_peptide[pair_peptide[pair]]

    def q_in_run(score: np.ndarray, entry: np.ndarray) -> np.ndarray:
        is_t, pair = library.decoy_rank[entry] == 0, library.pair_id[entry].astype(np.int64)
        stratum = None if library.stratum is None else library.stratum[entry]
        if stratum is None or np.unique(stratum).size <= 1:
            return _fast_mk_qvalues(score, is_t, pair, m, n_pairs_u)[0]
        if library.displaced is not None:
            return stratified_mk_qvalues(score, is_t, pair, m, stratum)[0]
        return marginal_subgroup_mk_qvalues(score, is_t, pair, m, stratum)

    others: OtherRuns | None = None
    if several:
        looks = []
        for rec_r in dia_runs:
            win = rec_r["win"]
            t = np.flatnonzero(library.decoy_rank[win["prec_idx"]] == 0)
            t = t[np.argsort(library.pair_id[win["prec_idx"][t]], kind="stable")]
            looks.append(Look(library.pair_id[win["prec_idx"][t]].astype(np.int64), win["rt_apex"][t], win["ratio"][t], lambda win=win, t=t: win["frag_areas"][t], of_protein(rec_r), rec_r["searched"], at_large=rec_r.get("at_large"), calibrated=(rec_r["by_peptide"] is not None)))
        others = OtherRuns(looks, n_pairs_u, n_threads)
        q_first = []
        for r, rec_r in enumerate(dia_runs):
            e = rec_r["win"]["prec_idx"]
            q_r = np.ones(n_pairs_u)
            if e.size:
                t = library.decoy_rank[e] == 0
                q_r[library.pair_id[e[t]]] = q_in_run(rec_r["win"]["ratio"] + others.prior_of(library.pair_id[e], r), e)[t]
            q_first.append(q_r[looks[r].pair])
        others.align(q_first, lambda x, y, r: _fit_smooth_monotone_curve(x, y, *dia_runs[r]["cal_params"][7:9]), [rec["cycle"] / math.sqrt(12.0) for rec in dia_runs])
        runs_diag["runs"] = {}
        del q_first, looks

    def table(rows: dict[str, np.ndarray]) -> pd.DataFrame:
        """The columns that the result shows of rows of precursors in runs."""
        e = rows["prec_idx"]
        pair, rank, peptide, _ = of_rows(e)
        cell = peptide * (m + 1) + rank.astype(np.int64)
        out: dict[str, Any] = {
            "prec_idx": e, **{k: rows[k] for k in ("peak_rank", "apex_scan_idx", "rt_apex", "fwhm_scans", "run_idx")}, "run_id": np.array(run_ids, dtype=object)[rows["run_idx"]],
            "pair_id": pair.astype(np.int32), "decoy_rank": rank, "is_target": rank == 0, "charge": library.charge[e], "irt": library.irt[e],
            **{k: rows[k] for k in ("rt_z", "frag_med_ppm", "frag_mad_ppm", "ms1_ppm", "ms1_area", "xic_area", "rank_score", "base_score", "own_score", "score", "delta_rank_peak")},
        }
        if bool((rows["mobility"] > 0.0).any()):
            out["ion_mobility"] = rows["mobility"]          # 1/K0 of the fragments, in V s / cm^2
        out.update({f"fa_{k}": rows["frag_areas"][:, k] for k in range(12)})
        out.update(precursor_q=precursor_q[e], run_precursor_q=rows["run_precursor_q"], spectrum_q=precursor_q[e], orig_pep_id=peptide.astype(np.int32), peptide_q=peptide_q[e])
        out.update({name: _take_str_series(text, e) for name, text in zip(("sequence", "mod_sequence", "proteins"), texts)})
        out.update(protein_group=_take_str_series(group_text, cell), protein_q=protein_q[cell], run_protein_q=rows["run_protein_q"])
        return pd.DataFrame(out, copy=False)

    texts = tuple(_build_pa_large_str(text) for text in (library.pep_seq, library.mod_seq, library.proteins))
    parts, best_parts, first_looks, moved = [], [], [], []
    for r, rec_r in enumerate(dia_runs):
        win = rec_r.pop("win")
        standing, ratio = win.pop("standing"), win.pop("ratio", None)
        if pair_phos_info:
            first_looks.append((win["prec_idx"], standing))
        if others is None:
            rows = {**win, "own_score": win["score"], "score": all_told, "run_precursor_q": q_x, "run_protein_q": None}
        else:
            again = look_again(
                r, others, win["prec_idx"], ratio, win["rt_apex"].astype(np.float64), library.pair_id, library.decoy_rank, library.displaced, pair_cv_gid,
                rec_r["rt_tol_comp"], m, fdr, q_in_run,
                lambda r, *asked: _extract_again(dia_runs[r], library, *asked, (seq_buf_all, seq_off_all, use_xby_all), n_pairs_u, n_threads), n_threads,
            )
            runs_diag["runs"][run_ids[r]] = again.info
            at = np.full(n_prec, -1, dtype=np.int64)
            at[win["prec_idx"]] = np.arange(win["prec_idx"].size)
            before, stays, new = at[again.entry], np.flatnonzero(again.hit < 0), np.flatnonzero(again.hit >= 0)
            pieces = [{k: v[before[stays]] for k, v in win.items()}]
            if new.size:
                h, hit = again.hits, again.hit[new]
                gap = _delta_rank_peak_contiguous(again.first, h["prec_idx"].astype(np.int64))
                pieces.append(_winner_rows(h, hit, r, again.late[hit], again.first[hit], again.own[new], gap[hit], rec_r["mobility"] is not None))
            order = np.concatenate([stays, new])
            moved.append(again.entry[new[before[new] >= 0]])
            # In a run a precursor is wrong at least as often as it is wrong at all: errors with a real cause repeat in every run.
            rows = {**_join_dia_winners(pieces), "own_score": again.own[order], "score": (again.own + again.prior)[order], "run_precursor_q": np.maximum(again.q[order], precursor_q[again.entry[order]])}
            del again, pieces, at, before
        rows["run_idx"] = np.full(rows["prec_idx"].size, r, dtype=np.int32)
        e = rows["prec_idx"]
        pair, rank, peptide, fits = of_rows(e)
        cell = peptide * (m + 1) + rank.astype(np.int64)
        rows["run_protein_q"] = protein_q[cell]
        if others is not None:
            rows["run_protein_q"] = np.ones(e.size)
            k = np.arange(e.size) if fits is None else np.flatnonzero(fits)
            if k.size:
                seen = k[np.flatnonzero(_fast_collapse_and_fdr(rows["own_score"][k], rank[k] == 0, peptide[k], cell[k], m, n_il * (m + 1), n_il)[1])]
                here = infer_protein_groups(rows["own_score"][seen], rank[seen].astype(np.int32), peptide[seen].astype(np.int32), off_p, ids_p_arr, all_prots, m, n_threads, complete=True)
                rows["run_protein_q"][k] = here.attested_q_of(peptide[k], rank[k], groups)
        best_here = for_peptides[e] & (best_run[e] == r)
        best_called = (precursor_q[e] <= fdr) & (best_run[e] == r)
        for listed, which in ((parts, (rows["run_precursor_q"] <= 0.5) | best_here | best_called), (best_parts, best_here)):      # a list that goes further holds more wrong rows than right ones
            k = np.flatnonzero(which)
            listed.append({name: v[k] for name, v in rows.items()})
        rec_r["strips"] = rec_r["ms1_scans"] = rec_r["cells"] = rec_r["mobility"] = rec_r["by_peptide"] = None
    if others is not None:
        runs_diag.update(others.info)
    del others, best_run, for_peptides
    precs = table(_join_dia_winners(parts))
    of_peptides = _join_dia_winners(best_parts)
    k = np.lexsort((-of_peptides["score"], peptide_q[of_peptides["prec_idx"]]))
    peptides = table({name: v[k] for name, v in of_peptides.items()})
    del parts, best_parts, of_peptides
    res_diag: dict[str, Any] = dict(res_diags_all[0]) if len(res_diags_all) == 1 else {
        "per_run": res_diags_all,
        "n_rows_peaks": int(sum(d["n_rows_peaks"] for d in res_diags_all)),
        "used_rescoring": any(d["used_rescoring"] for d in res_diags_all),
        "converged": all(d["converged"] for d in res_diags_all),
    }
    res_diag["protein_prior"] = prior_diag

    # Vectorized interference-weighted cross-run precursor quant -> MaxLFQ protein roll-up
    prot_mat, cnt_mat, norm_shifts = _quantify_dia_proteins(precs, run_ids, fdr, n_threads=n_threads)

    run_obs = pd.DataFrame(run_meta_rows).set_index("run_id")
    run_obs["norm_shift_log2"] = run_obs.index.map(lambda r: norm_shifts.get(r, 0.0))
    _attach_design(run_obs, design)

    if ptm_rows_dia:
        # Fu & Qian (2014) subgroup Multi-Knockoff+ FDR on phospho-bearing DIA precursors
        entry, run = np.concatenate([e for e, _ in first_looks]), np.repeat(np.arange(len(first_looks)), [e.size for e, _ in first_looks])
        pair, rank, peptide, _ = of_rows(entry)
        is_t, told = rank == 0, odds(np.concatenate([standing for _, standing in first_looks]), peptide)
        k = np.flatnonzero(np.isin(pair, np.fromiter(pair_phos_info.keys(), dtype=np.int64, count=len(pair_phos_info))))
        key_q_d = {}
        if k.size:
            q_k = np.maximum(precursor_q[entry[k]], collapse_and_fdr(told[k], is_t[k], pair[k], entry[k].astype(np.int64), m)[0])
            wrong_k = np.maximum(match_error(told, is_t, m)[k], match_error(told[k], is_t[k], m))
            for r, gone in enumerate(moved):
                q_k[(run[k] == r) & np.isin(entry[k], gone)] = 1.0          # its phosphates were placed at the peak of the first look
            key_q_d = dict(zip(zip(run[k].tolist(), entry[k].tolist()), zip(q_k.tolist(), told[k].tolist(), wrong_k.tolist())))
        for rec in ptm_rows_dia:
            row = rec["row"]
            row["spectrum_q"], row["score"], row["match_error"] = key_q_d.get((row["_canon_ri"], row["prec_idx"]), (1.0, 0.0, 1.0))
            row["precursor_q"] = row["spectrum_q"]
        loc_rows_d = finalize_phospho_localization(ptm_rows_dia, fdr=fdr, flr=flr)
        for lr_row in loc_rows_d:
            orig_rid = lr_row.pop("_orig_run_id", None)
            lr_row.pop("_canon_ri", None)
            if orig_rid is not None:
                lr_row["run_id"] = orig_rid
        ptm_df_d = pd.DataFrame(loc_rows_d)
    else:
        ptm_df_d = pd.DataFrame(columns=_EMPTY_PTM_COLS)

    diag = {
        "mode": "dia",
        "n_library_precursors_total": int(library.n_prec),
        "n_decoys_per_target": m,
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "calibration": cal_diags,
        "rescoring": res_diag,
        "across_runs": runs_diag,
        "converged": bool(res_diag.get("converged", True)),
        "nan_count": int(sum(np.isnan(v).sum() for v in (precs["score"], all_told, q_x))),
        "inf_count": int(sum(np.isinf(v).sum() for v in (precs["score"], all_told, q_x))),
        "cap_hit": not bool(res_diag.get("converged", True)),
        "fdr_target": float(fdr),
        "flr_target": float(flr),
    }
    return CupellaResult(
        mode="dia", psms=precs, peptides=peptides, proteins=proteins,
        ptm_sites=ptm_df_d, protein_matrix=prot_mat, precursor_counts=cnt_mat,
        run_metadata=run_obs, diagnostics=diag,
    )


def _quantify_dia_proteins(
    precs: pd.DataFrame,
    run_ids: list[str],
    fdr: float,
    n_threads: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    conf_m = (
        precs["is_target"].to_numpy(dtype=bool)
        & (precs["precursor_q"].to_numpy(dtype=np.float64) <= fdr)
        & (precs["protein_q"].to_numpy(dtype=np.float64) <= fdr)
    )
    if "run_precursor_q" in precs.columns:
        conf_m &= precs["run_precursor_q"].to_numpy(dtype=np.float64) <= fdr
    if "run_protein_q" in precs.columns:
        conf_m &= precs["run_protein_q"].to_numpy(dtype=np.float64) <= fdr
    if not conf_m.any():
        return pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), {r: 0.0 for r in run_ids}
    n_runs = len(run_ids)
    conf_idx = np.flatnonzero(conf_m)
    area = np.column_stack([precs[f"fa_{i}"].to_numpy(dtype=np.float32)[conf_idx] for i in range(6)])
    survey = precs["ms1_area"].to_numpy(dtype=np.float32)[conf_idx] if "ms1_area" in precs.columns else np.zeros(conf_idx.size, dtype=np.float32)
    pidx = precs["prec_idx"].to_numpy(dtype=np.int64)[conf_idx]
    if "run_idx" in precs.columns:
        ridx = precs["run_idx"].to_numpy(dtype=np.int32)[conf_idx]
    else:
        run_pos = {r: i for i, r in enumerate(run_ids)}
        ridx = np.fromiter((run_pos[r] for r in precs["run_id"].iloc[conf_idx]), dtype=np.int32, count=conf_idx.size)
    group, pg_uniques = pd.factorize(precs["protein_group"].iloc[conf_idx], sort=True)
    n_pg = len(pg_uniques)

    # By group, precursor and run
    order = np.lexsort((ridx, pidx, group))
    group, pidx, ridx, area, survey = group[order], pidx[order], ridx[order], area[order], survey[order]
    seen = np.any(np.isfinite(area) & (area > 0.0), axis=1)
    cnt_arr = np.bincount(group * n_runs + ridx, weights=seen, minlength=n_pg * n_runs).reshape(n_pg, n_runs).astype(np.int32)
    if n_runs == 1:
        area_f = area.astype(np.float64)
        total = np.bincount(group, weights=np.sum(np.where(np.isfinite(area_f) & (area_f > 0.0), area_f, 0.0), axis=1), minlength=n_pg)
        with np.errstate(divide="ignore"):
            prot_arr = np.where(total > 0.0, np.log2(total), np.nan)[:, None]
    else:
        first_row = np.append(np.flatnonzero(np.concatenate(([True], (pidx[1:] != pidx[:-1]) | (group[1:] != group[:-1])))), group.size)
        of_row = group[first_row[:-1]]
        prot_arr = ext.transition_maxlfq(ridx, area, survey, first_row, np.append(np.flatnonzero(np.concatenate(([True], of_row[1:] != of_row[:-1]))), of_row.size), n_runs, int(max(1, n_threads)))

    pg_names = pg_uniques.tolist()
    df_mat = pd.DataFrame(prot_arr, index=pg_names, columns=run_ids)
    df_mat.index.name = "protein_group"
    df_cnt = pd.DataFrame(cnt_arr, index=pg_names, columns=run_ids)
    df_cnt.index.name = "protein_group"
    df_norm, shifts = delayed_normalize_runs(df_mat)
    return df_norm, df_cnt, shifts


_EMPTY_PSM_COLS = ["run_id", "scan_num", "sequence", "charge", "own_score", "score", "spectrum_q", "peptide_q", "protein_q", "run_protein_q", "is_target", "decoy_rank", "proteins"]
_EMPTY_DIA_PSM_COLS = ["run_id", "run_idx", "prec_idx", "pair_id", "sequence", "mod_sequence", "charge", "rt_apex", "own_score", "score", "precursor_q", "run_precursor_q", "spectrum_q", "peptide_q", "protein_q", "run_protein_q", "is_target", "decoy_rank", "proteins", "protein_group"]
_EMPTY_PEP_COLS = ["run_id", "sequence", "own_score", "score", "peptide_q", "protein_q", "run_protein_q", "is_target", "decoy_rank", "proteins"]
_EMPTY_PTM_COLS = ["run_id", "scan_num", "sequence", "localized_sites_1based", "localized_residues", "site_prob", "n_isomers", "is_target", "is_pala_decoy", "spectrum_q", "lflr", "global_flr", "passes_flr"]
_EMPTY_META_COLS = ["run_id", "file", "mode", "n_spectra"]


def _normalize_design(design: pd.DataFrame | str | Path | None) -> pd.DataFrame | None:
    if design is None:
        return None
    if isinstance(design, (str, Path)):
        df = pd.read_csv(design, sep="\t", dtype={"run_id": str})
        if "run_id" in df.columns:
            raw_rid = pd.read_csv(design, sep="\t", usecols=["run_id"], dtype={"run_id": str}, keep_default_na=False)["run_id"]
            df["run_id"] = raw_rid.mask(raw_rid == "", np.nan)
    else:
        df = design.copy()
    if "run_id" not in df.columns:
        raise ValueError("Design table must contain a required 'run_id' column")
    rcol = df["run_id"]
    if rcol.isna().any():
        raise ValueError("Design table contains missing values in 'run_id'")
    check_col = rcol.cat.categories if isinstance(rcol.dtype, pd.CategoricalDtype) else rcol
    if (
        pd.api.types.is_bool_dtype(check_col)
        or pd.api.types.is_float_dtype(check_col)
        or pd.api.types.is_complex_dtype(check_col)
        or pd.api.types.is_datetime64_any_dtype(check_col)
        or pd.api.types.is_timedelta64_dtype(check_col)
        or (check_col.dtype == object and any(isinstance(v, (bool, np.bool_, float, np.floating, complex, np.complexfloating, pd.Timestamp, pd.Timedelta)) for v in check_col))
    ):
        raise ValueError("Design table 'run_id' must be string or integer dtype, not float or bool (or complex, datetime, timedelta)")
    df["run_id"] = rcol.astype(str)
    if (df["run_id"].str.strip() == "").any():
        raise ValueError("Design table contains empty or whitespace-only 'run_id' entries")
    if df["run_id"].duplicated().any():
        dups = sorted(df.loc[df["run_id"].duplicated(), "run_id"].unique().tolist())
        raise ValueError(f"Design table contains duplicate run_id entries: {dups[:5]}")
    return df


def _attach_design(run_obs: pd.DataFrame, design: pd.DataFrame | None) -> None:
    if design is None:
        return
    dd = design.set_index("run_id") if "run_id" in design.columns else design.copy()
    dd.index = dd.index.astype(str)
    if len(dd) > 0 and len(run_obs) > 0 and not (dd.index.get_indexer(run_obs.index) >= 0).any():
        raise ValueError(f"Design table contains no 'run_id' matching search runs: {list(run_obs.index)[:5]}")
    for col in dd.columns:
        run_obs[col] = dd[col].reindex(run_obs.index)


def _empty_result(
    mode: str,
    run_meta_rows: list[dict[str, Any]],
    diag: dict[str, Any],
    design: pd.DataFrame | None = None,
) -> CupellaResult:
    diag = {"converged": True, "nan_count": 0, "inf_count": 0, "cap_hit": False, **diag}
    if run_meta_rows:
        obs = pd.DataFrame(run_meta_rows).set_index("run_id")
        _attach_design(obs, design)
    else:
        obs = pd.DataFrame(columns=_EMPTY_META_COLS).set_index("run_id")
    rids = list(obs.index)
    pg_idx = pd.Index([], name="protein_group")
    return CupellaResult(
        mode=mode,
        psms=pd.DataFrame(columns=_EMPTY_DIA_PSM_COLS if mode == "dia" else _EMPTY_PSM_COLS),
        peptides=pd.DataFrame(columns=_EMPTY_PEP_COLS),
        proteins=pd.DataFrame(columns=list(PROTEIN_COLUMNS)),
        ptm_sites=pd.DataFrame(columns=_EMPTY_PTM_COLS),
        protein_matrix=pd.DataFrame(index=pg_idx, columns=rids),
        precursor_counts=pd.DataFrame(index=pg_idx, columns=rids),
        run_metadata=obs,
        diagnostics=diag,
        precursors=pd.DataFrame(columns=["run_id", "protein_group", "proteins", "sequence", "charge", "n_mods", "mod_pos0", "mod_type0", "mod_pos1", "mod_type1", "calc_mass", "peptide_q", "protein_q", "run_idx", "minute", "amount", "q", "by_spectrum"]) if mode == "dda" else None,
    )


def search(
    spectra: str | Path | Sequence[str | Path],
    fasta: str | Path | None = None,
    *,
    library: str | Path | SpectralLibrary | None = None,
    modifications: Sequence[str] | None = None,
    enzyme: str = "trypsin",
    design: pd.DataFrame | str | Path | None = None,
    fdr: float = 0.01,
    flr: float = 0.01,
    threads: int | None = None,
    label_impurities: str | Path | pd.DataFrame | None = None,
    decoy_seed: int = 0,
) -> CupellaResult:
    """Run zero-tuning, entrapment-audited DDA or DIA proteomics search and quantification.

    Acquisition mode (DDA vs DIA), MS2 resolution (FTMS vs ITMS), mass shift/tolerance,
    retention-time alignment, and chromatographic peak width are all self-calibrated directly
    from the input spectra. `label_impurities` is the isotope table on the certificate of a TMT lot; without it, isotopic
    impurities are computed from the atoms of the labels.
    """
    if not (0.0 < fdr < 1.0) or not (0.0 < flr < 1.0):
        raise ValueError("fdr and flr must lie strictly in (0, 1)")
    if isinstance(spectra, (str, Path)):
        paths = [Path(spectra)]
    else:
        paths = [Path(s) for s in spectra]
    if not paths:
        raise ValueError("At least one spectra file (.mzML, .mgf or a timsTOF .d folder) is required")
    for p in paths:
        if not p.is_file() and not is_tims(p):
            raise FileNotFoundError(f"Spectra file not found: {p}")
    paths = sorted(paths, key=lambda p: (p.name, str(p)))
    fasta_path = Path(fasta) if fasta is not None else None
    if fasta_path is None and library is None:
        raise ValueError("Provide a FASTA database, a spectral library, or both")
    if fasta_path is not None and not fasta_path.is_file():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    n_threads = int(threads) if threads is not None and threads > 0 else max(1, min(16, os.cpu_count() or 1))
    design_df = _normalize_design(design)

    # Detect acquisition mode from the first run (unless library explicitly given)
    at_hand: list[Any] = []
    if library is not None:
        mode = "dia"
    else:
        at_hand.append(_load_run(paths[0], n_threads))
        m0 = at_hand[0].metadata()
        mode = detect_acquisition_mode(m0)

    enz_parsed = _parse_enzyme(enzyme)
    enz_name, enz_code, _, _, _ = enz_parsed
    ox_m, phos, pala, carbam, cvar_mods, cstat_mods, tmt_kit = _parse_modifications_ext(modifications)
    if label_impurities is not None and tmt_kit is None:
        raise ValueError("label_impurities needs a TMT kit among the modifications")
    impurities = None if label_impurities is None else read_impurities(label_impurities)
    if impurities is not None and tmt_kit is not None:
        neighbour_matrices([name for name, _ in _TMT_KITS[tmt_kit][1]], "tmtpro", impurities)      # refuses a table without all channels before the search
    if mode == "dia":
        if tmt_kit is not None or cstat_mods or (library is not None and (enz_code != 0 or cvar_mods)):
            raise ValueError(
                f"With a pre-built DIA library (or TMT/static mods), enzyme={enz_name!r} and custom mods are supported only in DDA mode."
            )
        if any(site != 0 for site, _, _ in cvar_mods):
            raise ValueError("Terminal custom variable modifications in DIA mode are supported only in DDA mode; use residue variable modifications.")
        if isinstance(library, SpectralLibrary):
            if int(library.n_decoys_per_target) != _N_DECOYS_PER_TARGET:
                raise ValueError(f"SpectralLibrary must have n_decoys_per_target={_N_DECOYS_PER_TARGET}, got {library.n_decoys_per_target}")
            lib_obj = library
        elif library is not None:
            lib_obj = load_tsv_library(library, n_decoys_per_target=_N_DECOYS_PER_TARGET, n_threads=n_threads, decoy_seed=decoy_seed)
        else:
            assert fasta_path is not None
            names, seqs = read_fasta(fasta_path)
            # Wide windows hold a modified peptide and its unmodified form together: decoys of modified forms keep the peptide.
            database = _DdaDatabase(names, seqs, enz_parsed, ox_m, phos, False, carbam, cvar_mods, [], n_threads, displaced_decoys=True, decoy_seed=decoy_seed)
            searches, teachers = [_search_directly(at_hand[0], database, cvar_mods, n_threads)], _Teachers()
            teachers.add(searches[0])
            if len(paths) > 1:
                at_hand.clear()             # one run in memory at a time; the library search reads them again
            for p in paths[1:]:
                searches.append(_search_directly(_load_run(p, n_threads), database, cvar_mods, n_threads))
                teachers.add(searches[-1])
            lib_obj, own = _library_of_runs(searches, teachers, database, fasta_path, enz_parsed, cvar_mods, n_threads)
            del database, searches, teachers
            ext.give_back_memory()
        result = _search_dia_pipeline(
            paths, fasta_path, lib_obj, fdr, flr, n_threads, design_df,
            at_hand=at_hand, pala_req=pala, carbam_req=carbam,
        )
        if library is None:
            result.own_library = lib_obj
            result.diagnostics["own_library"] = own
            result.diagnostics["library_source"] = own.get("library_source", "own_learned")
        else:
            result.own_library = lib_obj
            result.diagnostics["library_source"] = "external"
        return result

    assert fasta_path is not None
    return _search_dda_pipeline(
        paths, fasta_path, ox_m, phos, pala, carbam, fdr, flr, n_threads, design_df,
        at_hand=at_hand, custom_var_mods=cvar_mods, custom_static_mods=cstat_mods, tmt_kit=tmt_kit, enzyme=enzyme, impurities=impurities,
        decoy_seed=decoy_seed,
    )


def export_own_library(source: CupellaResult | SpectralLibrary, tsv_path: str | Path) -> Path:
    """Export a self-trained DIA SpectralLibrary (or CupellaResult.own_library) to reusable TSV."""
    if isinstance(source, CupellaResult):
        return source.export_own_library(tsv_path)
    if isinstance(source, SpectralLibrary):
        return write_tsv_library(source, tsv_path)
    raise TypeError(f"Expected CupellaResult or SpectralLibrary, got {type(source).__name__}")

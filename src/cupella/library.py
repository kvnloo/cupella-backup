"""FASTA and spectral library loading with collision-free paired decoy generation."""

from __future__ import annotations

import hashlib
import os
import tempfile
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


AA_MASS = {
    "G": 57.02146372057, "A": 71.03711378471, "S": 87.03202840427,
    "P": 97.05276384885, "V": 99.06841391299, "T": 101.04767846841,
    "C": 103.00918478471 + 57.02146372057, "I": 113.08406397713,
    "L": 113.08406397713, "N": 114.04292744114, "D": 115.02694302383,
    "Q": 128.05857750528, "K": 128.09496301400, "E": 129.04259308797,
    "M": 131.04048491299, "H": 137.05891185750, "F": 147.06841391299,
    "R": 156.10111102360, "Y": 163.06332853255, "W": 186.07931294986,
}
MASS_H2O = 18.01056468403
MASS_PROTON = 1.007276466621
MASS_OX = 15.99491461957
MASS_PHOS = 79.96633089


def read_fasta(path: str | Path) -> tuple[list[str], list[str]]:
    """Read protein FASTA into (names, uppercase_sequences)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"FASTA file not found: {p}")
    names: list[str] = []
    seqs: list[str] = []
    cur_name: str | None = None
    buf: list[str] = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith(">"):
                if cur_name is not None:
                    names.append(cur_name)
                    seqs.append("".join(buf).upper())
                hdr = ln[1:].strip()
                cur_name = hdr.split()[0] if hdr else f"prot_{len(names)}"
                buf = []
            else:
                buf.append(ln)
    if cur_name is not None:
        names.append(cur_name)
        seqs.append("".join(buf).upper())
    if not names:
        raise ValueError(f"FASTA file contains zero sequences: {p}")
    return names, seqs


def strip_mod_seq(mod_seq: str) -> str:
    return re.sub(r"\[[^\]]*\]|\([^)]*\)", "", mod_seq).replace("_", "")


def theoretical_by_mz(seq: str, charge: int, ion_type: str, ion_num: int, ion_z: int = 1,
                      mod_offsets: dict[int, float] | None = None) -> float:
    L = len(seq)
    if ion_num <= 0 or ion_num >= L:
        return -1.0
    m = 0.0
    if ion_type == "b":
        for i in range(ion_num):
            rm = AA_MASS.get(seq[i])
            if rm is None:
                return -1.0
            m += rm
            if mod_offsets and i in mod_offsets:
                m += mod_offsets[i]
        return (m + ion_z * MASS_PROTON) / ion_z
    else:
        for i in range(L - ion_num, L):
            rm = AA_MASS.get(seq[i])
            if rm is None:
                return -1.0
            m += rm
            if mod_offsets and i in mod_offsets:
                m += mod_offsets[i]
        return (m + MASS_H2O + ion_z * MASS_PROTON) / ion_z


@dataclass
class SpectralLibrary:
    """Compact CSR spectral library holding targets and m paired decoys (exact parity)."""
    n_prec: int
    n_decoys_per_target: int
    precursor_mz: np.ndarray     # (n_prec,) float64
    charge: np.ndarray           # (n_prec,) int32
    irt: np.ndarray              # (n_prec,) float64
    pair_id: np.ndarray          # (n_prec,) int32
    decoy_rank: np.ndarray       # (n_prec,) int32 (0=target, 1..m=decoy)
    pep_seq: list[str]           # stripped sequence
    mod_seq: list[str]
    proteins: list[str]
    frag_offsets: np.ndarray     # (n_prec+1,) int64
    frag_mz: np.ndarray          # (n_frag,) float64
    frag_int: np.ndarray         # (n_frag,) float32
    direct: Any = None           # per run, what its search without a library found for the entries (own_library.DirectEvidence)
    stratum: np.ndarray | None = None  # pair-symmetric (semi << 24) | var_mod_mask per entry for subgroup FDR
    frag_code: np.ndarray | None = None  # optional (n_frag,) int32 ion codes (type*10000 + z*1000 + num)
    displaced: np.ndarray | None = None  # (n_prec,) bool: decoy that keeps the peptide of its target and displaces the modification or the precursor
    frag_own: np.ndarray | None = None  # (n_frag,) bool: the unmodified peptide does not have this fragment
    forms: tuple[np.ndarray, np.ndarray] | None = None  # number and traits of the peptide form of every entry (own_library.form_keys)
    mobility: np.ndarray | None = None  # (n_prec,) float64: ion mobility 1/K0; NaN if not known. For a pair, that of its target counts
    mobility_sigma: float | None = None  # how far mobilities in the run at hand are from these, if that is known



def _pair_mod_strata_from_mod_seq(mod_seq: list[str], pair_id: np.ndarray, decoy_rank: np.ndarray) -> np.ndarray | None:
    n = len(mod_seq)
    if n == 0:
        return None
    n_p = int(pair_id.max()) + 1
    p_st = np.zeros(n_p, dtype=np.int32)
    extra_bits: dict[str, int] = {}
    _mod_re = re.compile(r"\(([^)]+)\)|\[([^\]]+)\]")
    for i in np.flatnonzero(decoy_rank == 0).tolist():
        ms = mod_seq[i]
        bits = 0
        if "UniMod:35" in ms or "15.9949" in ms or "Oxidation" in ms:
            bits |= 1
        if "UniMod:21" in ms or "79.966" in ms or "Phospho" in ms or "pAla" in ms:
            bits |= 2
        if "(" in ms or "[" in ms:
            for m_tok in _mod_re.finditer(ms):
                tok = (m_tok.group(1) or m_tok.group(2) or "").strip()
                if not tok:
                    continue
                low = tok.lower()
                if any(k in low for k in ("unimod:4", "carbamidomethyl", "57.021", "unimod:35", "15.9949", "oxidation", "unimod:21", "79.966", "phospho", "pala")):
                    continue
                bit = extra_bits.get(tok)
                if bit is None and len(extra_bits) < 20:
                    bit = 1 << (2 + len(extra_bits))
                    extra_bits[tok] = bit
                if bit is not None:
                    bits |= bit
        p_st[int(pair_id[i])] = bits
    return p_st[pair_id]


def _read_tsv_columns(path: Path, usecols: list[str]) -> tuple[dict[str, np.ndarray], int]:
    """Read only required TSV columns into numpy arrays (pyarrow when available, else pandas).

    Fails closed with UnicodeDecodeError when pyarrow falls back to binary columns on non-UTF8 bytes.
    """
    unique_cols = list(dict.fromkeys(usecols))
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.csv as pacsv  # type: ignore

        try:
            tbl = pacsv.read_csv(
                path,
                read_options=pacsv.ReadOptions(use_threads=True),
                parse_options=pacsv.ParseOptions(delimiter="\t"),
                convert_options=pacsv.ConvertOptions(
                    include_columns=unique_cols,
                    check_utf8=True,
                ),
            )
        except pa.ArrowInvalid as exc:
            msg = str(exc)
            if "utf8" in msg.lower() or "utf-8" in msg.lower():
                raise UnicodeDecodeError("utf-8", b"", 0, 1, msg) from exc
            raise
        out: dict[str, np.ndarray] = {}
        for c in unique_cols:
            col = tbl[c]
            arr = col.to_numpy(zero_copy_only=False)
            if pa.types.is_binary(col.type) or pa.types.is_large_binary(col.type):
                for val in arr:
                    if isinstance(val, (bytes, bytearray)):
                        val.decode("utf-8")
                raise UnicodeDecodeError("utf-8", b"", 0, 1, f"invalid UTF-8 in column {c!r}")
            out[c] = arr
        return out, tbl.num_rows
    except ImportError:
        _pd_kw: dict[str, Any] = {"sep": "\t", "usecols": unique_cols, "low_memory": False}
        if int(pd.__version__.split(".", 1)[0]) < 3:
            _pd_kw["float_precision"] = "round_trip"
        df = pd.read_csv(path, **_pd_kw)
        return {c: df[c].to_numpy() for c in unique_cols}, len(df)


def load_tsv_library(
    path: str | Path,
    n_decoys_per_target: int = 3,
    max_frags_per_prec: int = 12,
    n_threads: int = 0,
    decoy_seed: int = 0,
) -> SpectralLibrary:
    """Fast deterministic single-pass loader for DIA-NN / OpenSWATH / AlphaDIA TSV spectral libraries."""
    from . import _cupella_ext as ext

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Spectral library not found: {p}")
    fast = ext.load_tsv_library_mmap(str(p), int(n_decoys_per_target), int(max_frags_per_prec), int(n_threads), int(decoy_seed) & 0xFFFFFFFFFFFFFFFF)
    if fast is not None:
        if fast.get("empty", False):
            return SpectralLibrary(0, n_decoys_per_target, np.array([]), np.array([], np.int32), np.array([]),
                                   np.array([], np.int32), np.array([], np.int32), [], [], [],
                                   np.array([0], np.int64), np.array([]), np.array([], np.float32))
        return SpectralLibrary(
            n_prec=len(fast["pep_seq"]),
            n_decoys_per_target=int(n_decoys_per_target),
            precursor_mz=fast["prec_mz"],
            charge=fast["charge"],
            irt=fast["irt"],
            pair_id=fast["pair_id"],
            decoy_rank=fast["decoy_rank"],
            pep_seq=fast["pep_seq"],
            mod_seq=fast["mod_seq"],
            proteins=fast["proteins"],
            frag_offsets=fast["frag_offsets"],
            frag_mz=fast["frag_mz"],
            frag_int=fast["frag_int"],
            stratum=_pair_mod_strata_from_mod_seq(fast["mod_seq"], fast["pair_id"], fast["decoy_rank"]),
            mobility=fast.get("mobility"),
        )
    header_cols = pd.read_csv(p, sep="\t", nrows=0).columns.tolist()
    col_map = {c.lower(): c for c in header_cols}

    def pick(*opts: str) -> str:
        for o in opts:
            if o.lower() in col_map:
                return col_map[o.lower()]
        raise ValueError(f"Spectral library missing required column (tried {opts}; got {header_cols})")

    c_pmz = pick("PrecursorMz", "precursor_mz")
    c_fmz = pick("ProductMz", "FragmentMz", "product_mz", "fragment_mz")
    c_fint = pick("LibraryIntensity", "RelativeIntensity", "library_intensity", "fragment_intensity")
    c_z = pick("PrecursorCharge", "precursor_charge", "charge")
    c_mseq = pick("ModifiedPeptideSequence", "ModifiedPeptide", "Modified.Sequence", "modified_sequence", "PeptideSequence", "sequence")
    c_strip = col_map.get("strippedpeptide") or col_map.get("peptidesequence")
    c_irt = next((col_map[o] for o in ("normalizedretentiontime", "tr_recalibrated", "irt", "rt") if o in col_map), None)
    c_prot = next((col_map[o] for o in ("proteinid", "proteinname", "protein.ids", "uniprotid", "proteins", "protein") if o in col_map), None)
    c_decoy = next((col_map[o] for o in ("decoy",) if o in col_map), None)
    c_ftype = next((col_map[o] for o in ("fragmenttype", "fragmentiontype", "fragment_type") if o in col_map), None)
    c_fnum = next((col_map[o] for o in ("fragmentseriesnumber", "fragmentnumber", "fragment_number") if o in col_map), None)
    c_fz = next((col_map[o] for o in ("fragmentcharge", "fragment_charge") if o in col_map), None)
    c_mob = next((col_map[o] for o in ("precursorionmobility", "ionmobility", "ion_mobility", "mobility", "precursor_mobility") if o in col_map), None)

    need_cols = [c_pmz, c_fmz, c_fint, c_z, c_mseq]
    for opt_c in (c_strip, c_irt, c_prot, c_decoy, c_ftype, c_fnum, c_fz, c_mob):
        if opt_c is not None:
            need_cols.append(opt_c)

    cols, n_rows = _read_tsv_columns(p, need_cols)
    if n_rows == 0 or max_frags_per_prec <= 0:
        return SpectralLibrary(0, n_decoys_per_target, np.array([]), np.array([], np.int32), np.array([]),
                               np.array([], np.int32), np.array([], np.int32), [], [], [],
                               np.array([0], np.int64), np.array([]), np.array([], np.float32))

    if c_decoy is not None:
        dec_arr = np.asarray(cols[c_decoy])
        if dec_arr.dtype.kind in ("i", "u", "f", "b"):
            keep_t = dec_arr == 0
        else:
            def _is_zero_decoy(v: Any) -> bool:
                if isinstance(v, (bool, np.bool_)):
                    return not bool(v)
                if isinstance(v, (int, np.integer)):
                    return int(v) == 0
                if isinstance(v, (float, np.floating)):
                    return float(v) == 0.0
                s = str(v).strip()
                if not s:
                    return False
                try:
                    return int(s) == 0
                except ValueError:
                    try:
                        return float(s) == 0.0 and not any(c in "123456789" for c in s.lower().split("e")[0])
                    except ValueError:
                        return False
            keep_t = np.fromiter((_is_zero_decoy(v) for v in dec_arr.tolist()), dtype=bool, count=dec_arr.size)
        if not bool(keep_t.all()):
            cols = {k: v[keep_t] for k, v in cols.items()}
            n_rows = int(keep_t.sum())
            if n_rows == 0:
                return SpectralLibrary(0, n_decoys_per_target, np.array([]), np.array([], np.int32), np.array([]),
                                       np.array([], np.int32), np.array([], np.int32), [], [], [],
                                       np.array([0], np.int64), np.array([]), np.array([], np.float32))

    if c_ftype is not None and c_fnum is not None:
        # Fragments of a single residue: every peptide that ends alike shows them, but no decoy.
        single = pd.Series(cols[c_ftype]).astype(str).str[:1].str.lower().isin(["b", "y"]).to_numpy() & (pd.to_numeric(pd.Series(cols[c_fnum]), errors="coerce") == 1).to_numpy()
        cols = {k: v[~single] for k, v in cols.items()} if single.any() else cols
        n_rows -= int(single.sum())
        if n_rows == 0:
            return SpectralLibrary(0, n_decoys_per_target, np.array([]), np.array([], np.int32), np.array([]),
                                   np.array([], np.int32), np.array([], np.int32), [], [], [],
                                   np.array([0], np.int64), np.array([]), np.array([], np.float32))

    mseq_raw = cols[c_mseq]
    if mseq_raw.dtype.kind not in ("O", "U", "S"):
        mseq_raw = mseq_raw.astype(str)
    z_raw = np.asarray(cols[c_z], dtype=np.int32)
    fmz_raw = np.asarray(cols[c_fmz], dtype=np.float64)
    fint_raw = np.maximum(0.0, np.asarray(cols[c_fint], dtype=np.float32))
    # Preserve raw intensity sign/value for exact tie ordering (matches previous pandas sort on c_fint)
    fint_sort = np.asarray(cols[c_fint], dtype=np.float64)

    # Fast path when transitions of each (mod_seq, charge) are already stored contiguously (standard TSVs)
    if n_rows > 1:
        same_adj = (mseq_raw[1:] == mseq_raw[:-1]) & (z_raw[1:] == z_raw[:-1])
        run_starts = np.empty(int((~same_adj).sum()) + 1, dtype=np.int64)
        run_starts[0] = 0
        run_starts[1:] = np.flatnonzero(~same_adj) + 1
    else:
        same_adj = np.empty(0, dtype=bool)
        run_starts = np.array([0], dtype=np.int64)

    n_runs = run_starts.size
    run_mseq_l = [str(v) for v in mseq_raw[run_starts].tolist()]
    run_z_l = z_raw[run_starts].tolist()
    run_keys = [f"{ms}_{zv}" for ms, zv in zip(run_mseq_l, run_z_l)]
    is_contiguous = (len(set(run_keys)) == n_runs)

    if is_contiguous:
        run_ends = np.empty(n_runs, dtype=np.int64)
        run_ends[:-1] = run_starts[1:]
        run_ends[-1] = n_rows
        run_lens = run_ends - run_starts
        already_ordered = (n_rows <= 1) or bool(np.all(
            (fint_sort[:-1][same_adj] > fint_sort[1:][same_adj])
            | ((fint_sort[:-1][same_adj] == fint_sort[1:][same_adj]) & (fmz_raw[:-1][same_adj] <= fmz_raw[1:][same_adj]))
        ))
        if already_ordered:
            # Slice top max_frags_per_prec directly in O(n_rows)
            keep_lens = np.minimum(run_lens, int(max_frags_per_prec))
            if bool((keep_lens == run_lens).all()):
                # Every group fits within max_frags_per_prec
                g_ord = sorted(range(n_runs), key=run_keys.__getitem__)
                if g_ord == list(range(n_runs)):
                    keep_idx = None
                    starts = run_starts
                    foff = np.empty(n_runs + 1, dtype=np.int64)
                    foff[0] = 0
                    np.cumsum(keep_lens, out=foff[1:])
                    tgt_mseq = run_mseq_l
                else:
                    g_ord_a = np.asarray(g_ord, dtype=np.int64)
                    kl_s = keep_lens[g_ord_a]
                    foff = np.empty(n_runs + 1, dtype=np.int64)
                    foff[0] = 0
                    np.cumsum(kl_s, out=foff[1:])
                    tot_k = int(foff[-1])
                    keep_idx = np.repeat(run_starts[g_ord_a], kl_s) + (np.arange(tot_k, dtype=np.int64) - np.repeat(foff[:-1], kl_s))
                    starts = run_starts[g_ord_a]
                    tgt_mseq = [run_mseq_l[i] for i in g_ord]
            else:
                g_ord = sorted(range(n_runs), key=run_keys.__getitem__)
                g_ord_a = np.asarray(g_ord, dtype=np.int64)
                kl_s = keep_lens[g_ord_a]
                foff = np.empty(n_runs + 1, dtype=np.int64)
                foff[0] = 0
                np.cumsum(kl_s, out=foff[1:])
                tot_k = int(foff[-1])
                keep_idx = np.repeat(run_starts[g_ord_a], kl_s) + (np.arange(tot_k, dtype=np.int64) - np.repeat(foff[:-1], kl_s))
                starts = run_starts[g_ord_a]
                tgt_mseq = [run_mseq_l[i] for i in g_ord]
        else:
            gid = np.repeat(np.arange(n_runs, dtype=np.int64), run_lens)
            g_ord = sorted(range(n_runs), key=run_keys.__getitem__)
            old_to_new = np.empty(n_runs, dtype=np.int64)
            old_to_new[np.asarray(g_ord, dtype=np.int64)] = np.arange(n_runs, dtype=np.int64)
            gid_s = old_to_new[gid]
            ord_r = np.lexsort((fmz_raw, -fint_sort, gid_s))
            lens_s = run_lens[np.asarray(g_ord, dtype=np.int64)]
            off_s = np.empty(n_runs + 1, dtype=np.int64)
            off_s[0] = 0
            np.cumsum(lens_s, out=off_s[1:])
            pos_in_g = np.arange(n_rows, dtype=np.int64) - np.repeat(off_s[:-1], lens_s)
            keep_idx = ord_r[pos_in_g < max_frags_per_prec]
            kl_s = np.minimum(lens_s, int(max_frags_per_prec))
            foff = np.empty(n_runs + 1, dtype=np.int64)
            foff[0] = 0
            np.cumsum(kl_s, out=foff[1:])
            starts = keep_idx[foff[:-1]]
            tgt_mseq = [run_mseq_l[i] for i in g_ord]
    else:
        # General fallback for arbitrarily shuffled/interleaved TSV rows
        keys_s = pd.Series(mseq_raw).astype(str) + "_" + pd.Series(z_raw).astype(str)
        codes, uniques = pd.factorize(keys_s, sort=True)
        ord_r = np.lexsort((fmz_raw, -fint_sort, codes.astype(np.int64)))
        n_grp = len(uniques)
        lens_s = np.bincount(codes, minlength=n_grp).astype(np.int64)
        off_s = np.empty(n_grp + 1, dtype=np.int64)
        off_s[0] = 0
        np.cumsum(lens_s, out=off_s[1:])
        pos_in_g = np.arange(n_rows, dtype=np.int64) - np.repeat(off_s[:-1], lens_s)
        keep_idx = ord_r[pos_in_g < max_frags_per_prec]
        kl_s = np.minimum(lens_s, int(max_frags_per_prec))
        foff = np.empty(n_grp + 1, dtype=np.int64)
        foff[0] = 0
        np.cumsum(kl_s, out=foff[1:])
        starts = keep_idx[foff[:-1]]
        tgt_mseq = [str(v) for v in mseq_raw[starts].tolist()]

    n_tgt = starts.size
    if c_strip is not None:
        tgt_seq = [str(v) for v in cols[c_strip][starts].tolist()]
    else:
        tgt_seq = [strip_mod_seq(ms) for ms in tgt_mseq]
    tgt_pmz = np.asarray(cols[c_pmz][starts], dtype=np.float64)
    tgt_z = z_raw[starts].astype(np.int32, copy=False)
    tgt_irt = np.asarray(cols[c_irt][starts], dtype=np.float64) if c_irt is not None else np.zeros(n_tgt, dtype=np.float64)
    tgt_mob = None
    if c_mob is not None:
        raw_m = pd.to_numeric(pd.Series(cols[c_mob][starts]), errors="coerce").to_numpy(dtype=np.float64)
        tgt_mob = np.where(raw_m > 0.0, raw_m, np.nan)
    tgt_prot = [str(v) for v in cols[c_prot][starts].tolist()] if c_prot is not None else ["UNKNOWN"] * n_tgt

    fmz = fmz_raw if keep_idx is None else np.ascontiguousarray(fmz_raw[keep_idx], dtype=np.float64)
    fint = fint_raw if keep_idx is None else np.ascontiguousarray(fint_raw[keep_idx], dtype=np.float32)
    n_f = fmz.size
    if c_ftype is not None:
        ft_src = cols[c_ftype] if keep_idx is None else cols[c_ftype][keep_idx]
        # Fast path for single-char 'b'/'y' strings (avoids .str allocation on 15M rows)
        is_b = (ft_src == "b") | (ft_src == "B")
        is_y = (ft_src == "y") | (ft_src == "Y")
        if bool((is_b | is_y).all()):
            ftype = np.where(is_b, 0, 1).astype(np.uint8)
        else:
            ft_s = pd.Series(ft_src).astype(str).str.lower().str[0].to_numpy()
            ftype = np.where(ft_s == "b", 0, np.where(ft_s == "y", 1, 2)).astype(np.uint8)
    else:
        ftype = np.full(n_f, 2, dtype=np.uint8)
    if c_fnum is not None:
        fn_src = cols[c_fnum] if keep_idx is None else cols[c_fnum][keep_idx]
        fnum = np.ascontiguousarray(fn_src, dtype=np.int16)
    else:
        fnum = np.zeros(n_f, dtype=np.int16)
    if c_fz is not None:
        fz_src = cols[c_fz] if keep_idx is None else cols[c_fz][keep_idx]
        fz = np.maximum(1, np.asarray(fz_src, dtype=np.int32)).astype(np.uint8)
    else:
        fz = np.ones(n_f, dtype=np.uint8)

    # Filter out sequences with non-standard AA cleanly (C++ also checks, keep aligned)
    out = ext.expand_library_with_decoys(
        tgt_seq, tgt_pmz, tgt_z, tgt_irt, foff, fmz, fint, ftype, fnum, fz,
        int(n_decoys_per_target), int(n_threads), int(decoy_seed) & 0xFFFFFFFFFFFFFFFF,
    )
    oidx = out["orig_tgt_idx"].tolist()
    dr_l = out["decoy_rank"].tolist()
    pseq_l = out["pep_seq"]
    mseq_l = [tgt_mseq[oi] if dr == 0 else ext.project_mod_seq_to_decoy(tgt_mseq[oi], s, int(dr)) for oi, dr, s in zip(oidx, dr_l, pseq_l)]
    prot_l = [tgt_prot[oi] if dr == 0 else f"DECOY_{dr}|{tgt_prot[oi]}" for oi, dr in zip(oidx, dr_l)]

    return SpectralLibrary(
        n_prec=len(pseq_l),
        n_decoys_per_target=int(n_decoys_per_target),
        precursor_mz=out["prec_mz"],
        charge=out["charge"],
        irt=out["irt"],
        pair_id=out["pair_id"],
        decoy_rank=out["decoy_rank"],
        pep_seq=pseq_l,
        mod_seq=mseq_l,
        proteins=prot_l,
        frag_offsets=out["frag_offsets"],
        frag_mz=out["frag_mz"],
        frag_int=out["frag_int"],
        stratum=_pair_mod_strata_from_mod_seq(mseq_l, out["pair_id"], out["decoy_rank"]),
        mobility=(tgt_mob[out["orig_tgt_idx"]] if tgt_mob is not None else None),
    )


def build_insilico_library(
    ext: Any,
    fasta_path: str | Path,
    mz_min: float = 380.0,
    mz_max: float = 1000.0,
    n_decoys_per_target: int = 3,
    max_missed: int = 0,
    charges: tuple[int, ...] = (2, 3),
    max_precursors: int | None = None,
    enzyme_code: int = 0,
    min_len: int = 7,
    max_len: int = 25,
    n_shards: int = 1,
) -> SpectralLibrary:
    """Build an analytical, zero-pretrained-weights in-silico spectral library from a FASTA."""
    if n_decoys_per_target < 0:
        raise ValueError("n_decoys_per_target must be nonnegative")
    names, seqs = read_fasta(fasta_path)
    db = ext.build_digest_db(
        names, seqs, min_len, min(max_len, 25), max_missed, n_decoys_per_target,
        False, False, False, 0, True, enzyme_code == 0, 0, [], [], enzyme_code, 0, max(1, n_shards),
    )
    arrays = db.analytical_library(mz_min, mz_max, charges, max_precursors)
    return SpectralLibrary(
        n_prec=len(arrays["pep_seq"]),
        n_decoys_per_target=n_decoys_per_target,
        **arrays,
    )


def _infer_by_annotation(seq: str, mod_seq: str, frag_mz: float) -> tuple[str, int, int]:
    """Infer closest (b/y, series_number, charge) annotation for a fragment m/z when frag_code is absent."""
    mod_off: dict[int, float] = {}
    pos_i = 0
    res_i = -1
    n_m = len(mod_seq)
    while pos_i < n_m:
        ch = mod_seq[pos_i]
        if ch in "_-":
            pos_i += 1
            continue
        if ch in "([":
            cl = ")" if ch == "(" else "]"
            end = mod_seq.find(cl, pos_i + 1)
            if end < 0:
                break
            tag = mod_seq[pos_i + 1 : end]
            dm = 0.0
            if tag in ("UniMod:35", "UNIMOD:35", "Oxidation"):
                dm = MASS_OX
            elif tag in ("UniMod:21", "UNIMOD:21", "Phospho", "pAla"):
                dm = MASS_PHOS
            elif tag in ("UniMod:1", "UNIMOD:1", "Acetyl"):
                dm = 42.010564684
            elif tag in ("UniMod:7", "UNIMOD:7", "Deamidated"):
                dm = 0.984015583
            elif tag in ("UniMod:27", "UNIMOD:27"):
                dm = -18.010564684
            elif tag in ("UniMod:28", "UNIMOD:28"):
                dm = -17.026549101
            elif tag in ("UniMod:26", "UNIMOD:26"):
                dm = 39.99491462
            elif tag and tag[0] in "+-0123456789":
                try:
                    v = float(tag)
                    if abs(v - 57.021463735) >= 0.01:
                        dm = v
                except ValueError:
                    dm = 0.0
            if dm != 0.0:
                k_idx = 0 if res_i < 0 else res_i
                mod_off[k_idx] = mod_off.get(k_idx, 0.0) + dm
            pos_i = end + 1
            continue
        if ch in AA_MASS:
            res_i += 1
        pos_i += 1
    best: tuple[str, int, int] = ("", 0, 0)
    best_err = max(0.05, abs(frag_mz) * 50e-6)
    L = len(seq)
    for itype in ("b", "y"):
        for inum in range(1, L):
            for iz in (1, 2):
                tmz = theoretical_by_mz(seq, iz, itype, inum, iz, mod_off or None)
                if tmz > 0.0:
                    err = abs(tmz - frag_mz)
                    if err < best_err:
                        best_err = err
                        best = (itype, inum, iz)
    return best


def write_tsv_library(lib: SpectralLibrary, path: str | Path) -> Path:
    """Export target entries of a SpectralLibrary to standard DIA-NN/OpenSWATH TSV atomically."""
    out = Path(path)
    if out.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "PrecursorMz\tPrecursorCharge\tNormalizedRetentionTime\t"
        "ModifiedPeptideSequence\tStrippedPeptide\tProteinId\t"
        "ProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge"
    ) + ("\n" if lib.mobility is None else "\tPrecursorIonMobility\n")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(header)
            t_idxs = np.flatnonzero(np.asarray(lib.decoy_rank, dtype=np.int32) == 0).tolist()
            fcodes = lib.frag_code
            foff = lib.frag_offsets
            fmz = lib.frag_mz
            fint = lib.frag_int
            pmz = lib.precursor_mz
            chg = lib.charge
            irt = lib.irt
            pseq = lib.pep_seq
            mseq = lib.mod_seq
            prots = lib.proteins
            buf: list[str] = []
            for ti in t_idxs:
                lo = int(foff[ti])
                hi = int(foff[ti + 1])
                if hi <= lo:
                    continue
                s_pmz = f"{float(pmz[ti]):.9f}"
                s_z = str(int(chg[ti]))
                s_irt = f"{float(irt[ti]):.9g}"
                s_mseq = str(mseq[ti]).replace("\t", " ").replace("\n", " ")
                s_pseq = str(pseq[ti]).replace("\t", " ").replace("\n", " ")
                s_prot = str(prots[ti]).replace("\t", " ").replace("\n", " ")
                end = "\n" if lib.mobility is None else f"\t{lib.mobility[ti]:.5f}\n" if lib.mobility[ti] > 0.0 else "\t\n"
                for k in range(lo, hi):
                    if fcodes is not None and int(fcodes[k]) > 0:
                        cv = int(fcodes[k])
                        ft = "b" if (cv // 10000) == 0 else "y"
                        fn = cv % 1000
                        fz = max(1, (cv // 1000) % 10)
                    else:
                        ft, fn, fz = _infer_by_annotation(s_pseq, s_mseq, float(fmz[k]))
                    buf.append(
                        f"{s_pmz}\t{s_z}\t{s_irt}\t{s_mseq}\t{s_pseq}\t{s_prot}\t"
                        f"{float(fmz[k]):.9f}\t{float(fint[k]):.7g}\t{ft}\t{fn}\t{fz}{end}"
                    )
                if len(buf) >= 16384:
                    f.write("".join(buf))
                    buf.clear()
            if buf:
                f.write("".join(buf))
        os.replace(tmp_name, out)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return out

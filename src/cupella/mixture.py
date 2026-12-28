"""Several peptides per DDA fragment spectrum, and the spectrum model that a run learns from its own matches.

1. The confident matches of the ordinary search claim the peaks they explain.
2. Every further precursor that the survey scan shows inside the isolation window is searched against the peaks
   that are left, with the same scoring and the same calibration.
3. The confident matches train a fragment-spectrum model, cross-fitted over peptide families. It says how well
   each match, target or decoy, agrees with the spectrum its sequence should give.

All matches of a run then enter one rescoring model and one target-decoy competition per level.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import _cupella_ext as ext
from .fdr import group_cv_rescore, spectrum_level_mk_qvalues

# Agreement of a match with its predicted spectrum, in the order of the compiled kernel.
AGREEMENT_COLUMNS = (
    "spectral_angle", "spectral_angle_top10", "spectral_cosine", "spectral_divergence", "missing_share",
    "explained_share", "log_ratio_spread", "spectral_angle_b", "spectral_angle_y",
)
_EVIDENCE_COLUMNS = (
    "hyperscore", "poisson_ll", "xcorr", "xcorr_z", "delta_xcorr", "nl_xcorr",
    "delta_next", "delta_poisson",
    "matched_int_frac", "sqrt_cosine", "series_cont", "max_run",
    "n_b2", "n_y2", "frac_matched",
    "frag_rms_err", "frag_mass_ll", "ms1_iso_cos",
    "spec_z", "log_cand_cnt", "missed", "n_mods",
    "isotope_err", "pep_len",
)
def _mix64(x: np.ndarray, salt: int) -> np.ndarray:
    """SplitMix64 finalizer of a salted uint64 key."""
    with np.errstate(over="ignore"):
        z = np.asarray(x, dtype=np.uint64) ^ np.uint64(salt)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def evidence_matrix(psms: pd.DataFrame) -> np.ndarray:
    """Label-free evidence of every match for the rescoring model."""
    x = psms[list(_EVIDENCE_COLUMNS)].to_numpy(dtype=np.float64)
    iso = psms["isotope_err"].to_numpy(dtype=np.float64)
    x[:, _EVIDENCE_COLUMNS.index("isotope_err")] = np.abs(iso)
    charge = psms["charge"].to_numpy(dtype=np.int32)
    parts = [
        x,
        np.column_stack([
            (iso == 0).astype(np.float64),
            np.log1p(np.maximum(0.0, psms["rt_z"].to_numpy(dtype=np.float64))),
            np.log1p(np.maximum(0.0, psms["abs_pre_z"].to_numpy(dtype=np.float64))),
            (charge == 2).astype(np.float64),
            (charge == 3).astype(np.float64),
        ]),
    ]
    if "mobility_z" in psms:
        parts.append(np.log1p(psms[["mobility_z"]].fillna(1.0).to_numpy(dtype=np.float64)))      # a run may not measure it
    if "co_isolated" in psms:
        # Arcsine square root: the variance-stabilising scale of a proportion.
        further = psms["co_isolated"].to_numpy(dtype=np.float64)
        share = np.arcsin(np.sqrt(np.clip(psms["precursor_share"].to_numpy(dtype=np.float64), 0.0, 1.0)))
        left = np.arcsin(np.sqrt(np.clip(psms["unclaimed_share"].to_numpy(dtype=np.float64), 0.0, 1.0)))
        parts.append(np.column_stack([further, share, left, further * share]))
        parts.append(psms[list(AGREEMENT_COLUMNS)].to_numpy(dtype=np.float64))
    return np.hstack(parts)


def confident_matches(df: pd.DataFrame, cv_gid: np.ndarray, m: int, n_threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Out-of-fold score of the ordinary matches, the targets at 1% spectrum-level FDR, and every match, target or
    decoy, that scores at least as high as the weakest of them."""
    is_t = df["is_target"].to_numpy(dtype=bool)
    score, _ = group_cv_rescore(
        evidence_matrix(df), df["base_score"].to_numpy(dtype=np.float64), is_t, df["pair_id"].to_numpy(dtype=np.int64),
        m, n_folds=3, cv_group_ids=cv_gid, n_threads=n_threads,
    )
    hit = is_t & (spectrum_level_mk_qvalues(score, is_t, m) <= 0.01)
    return score, hit, (score >= score[hit].min()) if hit.any() else hit


def mod_kind(code: np.ndarray) -> np.ndarray:
    """Kind of a modification code; the two high bits number the decoys that carry it at a displaced mass."""
    return np.asarray(code) & 63


def match_table(df: pd.DataFrame, mod_mass: np.ndarray) -> Any:
    """Columns of `df` in the form the compiled kernels take. `mod_mass` maps a modification code to its mass.

    A decoy with a displaced modification keeps the chemistry of its target; only its ions are looked for elsewhere."""
    code = df[["mod_type0", "mod_type1"]].to_numpy(dtype=np.int64)
    pos = np.where(code > 0, df[["mod_pos0", "mod_pos1"]].to_numpy(dtype=np.int64), -1)
    mass = mod_mass[mod_kind(code)]
    move = mod_mass[code] - mass if bool((code > 63).any()) else None
    return ext.MatchTable(np.ascontiguousarray(df["spec_idx"].to_numpy(dtype=np.int32)), df["sequence"].tolist(), np.ascontiguousarray(df["charge"].to_numpy(dtype=np.int32)), pos.astype(np.int16), mass, move)


def model_folds(cv_gid: np.ndarray) -> np.ndarray:
    """Half of the peptide families each match belongs to (0 or 1); a target and its decoys share it."""
    return (_mix64(cv_gid, 0xA24BAED4963EE407) >> np.uint64(63)).astype(np.int32)


def fit_models(
    run: Any, matches: Any, charge: np.ndarray, score: np.ndarray, hit: np.ndarray, cv_gid: np.ndarray, masses: Any, tol: Any, n_threads: int, open_sites: bool = False, use_attention: bool = False,
) -> tuple[Any, np.ndarray]:
    """Two spectrum models, each trained on the confident matches of the other half of the peptide families.

    One spectrum per peptide family and charge, the best-scoring one, so abundant peptides do not dominate.
    An eighth of the families chooses the number of trees. `open_sites`: the residues given for the phosphates are not to be
    trusted; only fragments that are the same for every placement teach. Returns the models and the fold of every match."""
    fold = model_folds(cv_gid)
    held = (_mix64(cv_gid, 0x5BD1E9955BD1E995) >> np.uint64(61)) == 0
    use = np.flatnonzero(hit)
    if use.size:
        with np.errstate(over="ignore"):
            family = np.asarray(cv_gid, dtype=np.uint64) ^ (charge.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))
        use = use[np.lexsort((-score[use], family[use]))]
        use = use[np.concatenate(([True], family[use][1:] != family[use][:-1]))]
    train = np.zeros(charge.size, dtype=np.uint8)
    train[use] = 1
    return ext.fit_spectrum_models(run, matches, train, held.astype(np.uint8), fold, 2, masses, tol, n_threads, open_sites, use_attention), fold


def fit_spectrum_models(
    run: Any, df: pd.DataFrame, score: np.ndarray, hit: np.ndarray, cv_gid: np.ndarray,
    mod_mass: np.ndarray, masses: Any, tol: Any, n_threads: int, use_attention: bool = False,
) -> tuple[Any, np.ndarray]:
    """`fit_models` for matches in the columns of `df`."""
    return fit_models(run, match_table(df, mod_mass), df["charge"].to_numpy(), score, hit, cv_gid, masses, tol, n_threads, use_attention=use_attention)


def drop_repeats(further: pd.DataFrame, ordinary: pd.DataFrame) -> np.ndarray:
    """Rows of `further` to keep: one vote per spectrum and peptide pair, counting the ordinary match first."""
    if further.empty:
        return np.empty(0, dtype=np.int64)
    base = int(max(further["pair_id"].max(), ordinary["pair_id"].max())) + 1
    key = further["spec_idx"].to_numpy(dtype=np.int64) * base + further["pair_id"].to_numpy(dtype=np.int64)
    known = ordinary["spec_idx"].to_numpy(dtype=np.int64) * base + ordinary["pair_id"].to_numpy(dtype=np.int64)
    order = np.lexsort((np.arange(key.size), -further["base_score"].to_numpy(dtype=np.float64), key))
    first = np.concatenate(([True], key[order][1:] != key[order][:-1]))
    keep = np.sort(order[first])
    return keep[~np.isin(key[keep], known)]

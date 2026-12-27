"""Bruker timsTOF recordings (.d folders), read without the vendor's library."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd

# Points that a peak needs in survey and in fragment frames. A survey frame shows every ion in full: what left one point there is noise. A fragment of a
# weak peptide leaves no more than that.
LEAST_POINTS = (2, 1)
_LEAST_SCANS = 20           # of an isolation window, so that it can hold the mobility peak of an ion species


def is_tims(path: Path) -> bool:
    return path.is_dir() and (path / "analysis.tdf").is_file() and (path / "analysis.tdf_bin").is_file()


class _Tables:
    def __init__(self, folder: Path) -> None:
        self.db = sqlite3.connect(f"file:{quote(str(folder / 'analysis.tdf'))}?mode=ro&immutable=1", uri=True)
        self.meta = dict(self.db.execute("select Key, Value from GlobalMetadata").fetchall())
        self.names = {name for name, in self.db.execute("select name from sqlite_master where type in ('table', 'view')")}

    def table(self, name: str) -> pd.DataFrame:
        return pd.read_sql_query(f"select * from {name}", self.db) if name in self.names else pd.DataFrame()


def _mass_scale(t: _Tables, first: int) -> list[float]:
    """Constants of the flight time as a function of the square root of m/z (see tims_reader.hpp)."""
    c = t.table("MzCalibration").set_index("Id").loc[first]
    if int(c["ModelType"]) != 1:
        raise ValueError(f"timsTOF mass calibration of type {int(c['ModelType'])} is not known")
    return [float(c.get(k, 0.0)) for k in ("DigitizerTimebase", "DigitizerDelay", "C0", "C1", "C2", "C3", "C4", "dC1", "dC2", "T1", "T2")]


def _mobility_scale(t: _Tables, first: int, n_scans: int) -> np.ndarray:
    """1/K0 of every scan."""
    c = t.table("TimsCalibration").set_index("Id").loc[first]
    scan = np.arange(n_scans, dtype=np.float64)
    if int(c["ModelType"]) == 2:
        volt = c["C2"] + (c["C3"] - c["C2"]) * (scan - c["C0"] - c["C4"]) / (c["C1"] - c["C0"])
        return np.asarray(1.0 / (c["C6"] + c["C7"] / volt), dtype=np.float64)
    lo, hi = float(t.meta["OneOverK0AcqRangeLower"]), float(t.meta["OneOverK0AcqRangeUpper"])
    return hi - (hi - lo) * scan / n_scans


def _spread(ext: Any, path: str, offset: np.ndarray, scans: np.ndarray, frames: np.ndarray) -> tuple[float, float]:
    """Standard deviations of the points of one ion species, in scans and in time-of-flight bins, from how far apart points lie: pairs within two bins
    against pairs four to six bins apart, which are of different ions."""
    n_bins, n_scans = 8, 60
    pairs = np.asarray(ext.tims_separations(path, offset, scans, frames, n_bins, n_scans)).reshape(n_bins + 1, n_scans + 1)
    near = (pairs[:3].sum(axis=0) / 5.0 - pairs[4:7].sum(axis=0) / 6.0)[1:]
    half = 0.5 * near[:3].mean()
    k = int(np.argmax(near < half)) if (near < half).any() else near.size - 1
    at = k + (near[k - 1] - half) / max(1e-9, near[k - 1] - near[k]) if k > 0 else 1.0
    by_bin = pairs[:, 1:11].sum(axis=1)
    by_bin[0] *= 2.0
    over = np.maximum(by_bin[:4] - by_bin[4:7].mean(), 0.0)
    step = np.arange(4, dtype=np.float64)
    bins = float(np.sqrt((2.0 * over[1:] * step[1:] ** 2).sum() / max(1e-9, over[0] + 2.0 * over[1:].sum()) / 2.0))
    return float(np.clip(at / (1.17741 * np.sqrt(2.0)), 2.0, 40.0)), float(np.clip(bins, 0.5, 3.0))


def read_tims(ext: Any, folder: Path, n_threads: int = 0) -> Any:
    """Read a .d folder: survey frames as one spectrum each, fragment frames as one spectrum per isolation window (dia-PASEF) or per precursor, all its
    frames together (dda-PASEF)."""
    t = _Tables(folder)
    try:
        return _read_tims_tables(ext, folder, t, n_threads)
    finally:
        t.db.close()


def _read_tims_tables(ext: Any, folder: Path, t: _Tables, n_threads: int = 0) -> Any:
    if int(t.meta.get("TimsCompressionType", 2)) != 2:
        raise ValueError(f"{folder.name}: timsTOF data of this old kind cannot be read")
    path = str(folder / "analysis.tdf_bin")
    frames = t.table("Frames").sort_values("Id").reset_index(drop=True)
    row = pd.Series(np.arange(len(frames)), index=frames["Id"].to_numpy())
    offset, scans = frames["TimsId"].to_numpy(np.int64), frames["NumScans"].to_numpy(np.int32)
    minute = frames["Time"].to_numpy(np.float64) / 60.0
    kind = frames["MsMsType"].to_numpy()
    survey = np.flatnonzero((kind == 0) & (frames["NumPeaks"].to_numpy() > 0))
    parts = [pd.DataFrame({"frame": survey, "from": 0, "to": scans[survey], "spectrum": np.arange(survey.size), "level": 1, "minute": minute[survey], "precursor": 0.0, "lower": 0.0, "upper": 0.0, "charge": 0})]
    windows = t.table("DiaFrameMsMsInfo")
    if len(windows):
        w = windows.merge(t.table("DiaFrameMsMsWindows"), on="WindowGroup")
        if float((w["ScanNumEnd"] - w["ScanNumBegin"]).median()) < _LEAST_SCANS:
            raise ValueError(f"{folder.name}: isolation windows that move along with the mobility (diagonal-PASEF) cannot be searched")
        w["frame"] = row.loc[w["Frame"].to_numpy()].to_numpy()
        w = w.sort_values(["frame", "ScanNumBegin"], kind="stable")
        parts.append(pd.DataFrame({
            "frame": w["frame"].to_numpy(), "from": w["ScanNumBegin"].to_numpy(), "to": w["ScanNumEnd"].to_numpy(), "spectrum": np.arange(len(w)), "level": 2, "minute": minute[w["frame"].to_numpy()], "precursor": 0.0,
            "lower": (w["IsolationMz"] - 0.5 * w["IsolationWidth"]).to_numpy(), "upper": (w["IsolationMz"] + 0.5 * w["IsolationWidth"]).to_numpy(), "charge": 0,
        }))
    pasef = t.table("PasefFrameMsMsInfo")
    if len(pasef):
        w = pasef.merge(t.table("Precursors").rename(columns={"Id": "Precursor"}), on="Precursor")
        w["frame"] = row.loc[w["Frame"].to_numpy()].to_numpy()
        w = w.sort_values(["Precursor", "frame", "ScanNumBegin"], kind="stable")
        at = pd.Series(minute[w["frame"].to_numpy()], index=w.index).groupby(w["Precursor"]).transform("mean")
        mass = w["MonoisotopicMz"].fillna(w["LargestPeakMz"]) if "MonoisotopicMz" in w else w["LargestPeakMz"]
        parts.append(pd.DataFrame({
            "frame": w["frame"].to_numpy(), "from": w["ScanNumBegin"].to_numpy(), "to": w["ScanNumEnd"].to_numpy(), "spectrum": np.unique(w["Precursor"].to_numpy(), return_inverse=True)[1], "level": 2,
            "minute": at.to_numpy(), "precursor": mass.to_numpy(np.float64), "lower": (w["IsolationMz"] - 0.5 * w["IsolationWidth"]).to_numpy(), "upper": (w["IsolationMz"] + 0.5 * w["IsolationWidth"]).to_numpy(),
            "charge": w["Charge"].fillna(0).to_numpy(np.int32),
        }))
    before = 0
    for p in parts:
        p["spectrum"] += before
        before = int(p["spectrum"].max()) + 1 if len(p) else before
    pieces = pd.concat(parts, ignore_index=True)
    pieces["minute"] = pieces["minute"].astype(np.float32)
    first = pieces.drop_duplicates("spectrum").sort_values(["minute", "level", "lower", "upper", "precursor", "charge", "to"], ascending=[True, True, True, True, True, True, False], kind="stable")
    pieces["spectrum"] = pd.Series(np.arange(len(first)), index=first["spectrum"].to_numpy()).loc[pieces["spectrum"].to_numpy()].to_numpy()
    mobility = _mobility_scale(t, int(frames["TimsCalibration"].iloc[0]), int(scans.max()))
    sample = survey[np.unique(np.linspace(0.2 * survey.size, 0.8 * survey.size, 8).astype(np.int64))] if survey.size > 10 else survey
    spread = _spread(ext, path, offset, scans, sample.astype(np.int32)) if sample.size else (8.0, 1.0)
    return ext.read_tims(
        path, offset, scans, frames["T1"].to_numpy(np.float64), frames["T2"].to_numpy(np.float64), _mass_scale(t, int(frames["MzCalibration"].iloc[0])), mobility,
        pieces["frame"].to_numpy(np.int32), pieces["spectrum"].to_numpy(np.int32), pieces["from"].to_numpy(np.int32), pieces["to"].to_numpy(np.int32),
        first["level"].to_numpy(np.uint8), first["minute"].to_numpy(np.float32), first["precursor"].to_numpy(np.float64), first["lower"].to_numpy(np.float64), first["upper"].to_numpy(np.float64), first["charge"].to_numpy(np.int32),
        spread, LEAST_POINTS, (int(frames["NumPeaks"].iloc[np.unique(pieces["frame"].to_numpy())].sum()) if len(pieces) else 0), n_threads,
    )

#!/usr/bin/env python3
"""Reproducible benchmark runner for CUPELLA 0.15.0 (zero hardcoded paths).

Expects a data directory prepared from public PRIDE accessions (PXD002099, PXD007058,
PXD028735, PXD005573) and UniProt reviewed proteomes (Human UP000005640, Yeast UP000002311,
E. coli UP000000625, A. thaliana UP000006548, P. furiosus UP000001013).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import cupella
from cupella import library, twin


def entrapment_fdp(n_target: int, n_entrap: int, r: float) -> dict[str, Any]:
    """Wen et al. combined and lower-bound entrapment FDP."""
    comb, low = twin.ref_entrapment_fdp(n_target, n_entrap, r)
    return {
        "T": int(n_target),
        "E": int(n_entrap),
        "r": round(float(r), 6),
        "eFDP_comb": round(float(comb), 6),
        "eFDP_low": round(float(low), 6),
    }


def is_entrapment_only(protein_str: str) -> bool:
    toks = [t for t in str(protein_str).split(";") if t]
    return bool(toks) and all(t.startswith("ENTRAP|") for t in toks)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reproduce CUPELLA DDA/DIA/PTM entrapment benchmarks")
    ap.add_argument("--spectra", nargs="+", required=True, help="Input centroided .mzML or .mgf files")
    ap.add_argument("--fasta", default=None, help="Target + entrapment FASTA (entrapment headers prefixed ENTRAP|)")
    ap.add_argument("--library", default=None, help="Optional DIA-NN/OpenSWATH/AlphaDIA-format .tsv spectral library")
    ap.add_argument("--mod", action="append", default=None, help="Modifications (e.g. Oxidation@M, Phospho@STY, pAla)")
    ap.add_argument("--r-ratio", type=float, default=1.0, help="Entrapment-to-target peptide/precursor ratio r")
    ap.add_argument("--r-prot", type=float, default=1.0, help="Entrapment-to-target protein ratio r_prot")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads")
    ap.add_argument("--out", required=True, help="Output JSON report path")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    res = cupella.search(
        args.spectra,
        args.fasta,
        library=args.library,
        modifications=args.mod,
        threads=args.threads,
    )
    wall_s = time.perf_counter() - t0

    qcol = "precursor_q" if res.mode == "dia" else "spectrum_q"
    report: dict[str, Any] = {
        "package": "cupella",
        "version": cupella.__version__,
        "mode": res.mode,
        "threads": int(args.threads),
        "python": platform.python_version(),
        "wall_s": round(float(wall_s), 3),
        "diagnostics": res.diagnostics,
    }
    for name, tab, col, pcol, rr in (
        ("primary", res.psms, qcol, "proteins", args.r_ratio),
        ("peptide", res.peptides, "peptide_q", "proteins", args.r_ratio),
        ("protein", res.proteins, "protein_q", "protein_group", args.r_prot),
    ):
        for thr in (0.01, 0.05):
            sub = tab[(tab["is_target"]) & (tab[col] <= thr)] if not tab.empty else pd.DataFrame()
            n_e = int(sub[pcol].map(is_entrapment_only).sum()) if not sub.empty else 0
            report[f"{name}_{int(thr * 100)}pct"] = entrapment_fdp(len(sub) - n_e, n_e, rr)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_p} ({wall_s:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

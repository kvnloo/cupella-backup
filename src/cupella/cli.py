"""Command-line interface for CUPELLA (OnCourse atomic writes, Exits 0/2)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from . import __version__, search


def _atomic_write_json(path: Path, payload: dict) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="cupella",
        description="CUPELLA: zero-tuning, entrapment-audited DIA/DDA proteomics engine",
    )
    ap.add_argument("--version", action="version", version=f"cupella {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("search", help="Run DDA or DIA search, PTM localization, and MaxLFQ quantification")
    sp.add_argument("spectra", nargs="+", help="Input .mzML or .mgf file(s), or timsTOF .d folder(s)")
    sp.add_argument("--fasta", default=None, help="Protein database .fasta")
    sp.add_argument("--library", default=None, help="Optional spectral library .tsv")
    sp.add_argument("--mod", action="append", default=None, help="Biological modification (e.g. Oxidation@M, Phospho@STY, Acetyl@N-term, TMT10)")
    sp.add_argument("--label-impurities", default=None, help="Optional isotope table of the TMT lot (TSV or CSV: a row per channel; columns such as -13C, -15N, +15N, +13C, in percent)")
    sp.add_argument("--enzyme", default="trypsin", help="Protease/digestion assay: trypsin (default), semi-tryptic, lysc, chymotrypsin, gluc, aspn, argc, nonspecific/hla, none (the FASTA file lists peptides)")
    sp.add_argument("--design", default=None, help="Optional sample design TSV (must contain run_id column)")
    sp.add_argument("--fdr", type=float, default=0.01, help="Nominal FDR target (default: 0.01)")
    sp.add_argument("--flr", type=float, default=0.01, help="Nominal PTM FLR threshold; sets passes_flr in ptm_sites.tsv (default: 0.01)")
    sp.add_argument("--threads", type=int, default=None, help="CPU thread count")
    sp.add_argument("--decoy-seed", type=int, default=0, help="Deterministic integer seed for paired decoy generation (default: 0)")
    sp.add_argument("--out", required=True, help="Output directory")
    sp.add_argument("--h5ad", action="store_true", help="Also write protein_matrix.h5ad AnnData")
    sp.add_argument("--save-library", default=None, help="Export the self-trained (or loaded) DIA spectral library to a reusable TSV file")
    sp.add_argument("--all-rows", action="store_true", help="Write all unfiltered rows to psms.tsv and peptides.tsv (default filters to q <= max(fdr, 0.05))")

    args = ap.parse_args(argv)
    if args.cmd == "search":
        try:
            res = search(
                args.spectra,
                args.fasta,
                library=args.library,
                modifications=args.mod,
                enzyme=args.enzyme,
                design=args.design,
                fdr=args.fdr,
                flr=args.flr,
                threads=args.threads,
                label_impurities=args.label_impurities,
                decoy_seed=args.decoy_seed,
            )
            out_dir = Path(args.out)
            res.write(out_dir, write_h5ad=args.h5ad, write_all=args.all_rows)
            _atomic_write_json(out_dir / "diagnostics.json", res.diagnostics)
            if args.save_library:
                exported = res.export_own_library(args.save_library)
                res.diagnostics["saved_library_path"] = str(exported)
                _atomic_write_json(out_dir / "diagnostics.json", res.diagnostics)
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            sys.stderr.write(f"cupella error: {exc}\n")
            return 2
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

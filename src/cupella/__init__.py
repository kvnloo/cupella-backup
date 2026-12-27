"""CUPELLA: open-source, zero-tuning, entrapment-audited DIA/DDA proteomics."""

from __future__ import annotations

__version__ = "0.15.0"

from .engine import CupellaResult, export_own_library, search

__all__ = ["__version__", "CupellaResult", "export_own_library", "search"]

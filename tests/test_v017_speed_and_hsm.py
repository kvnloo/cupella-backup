"""Tests for Rousseeuw-Leroy shortest-half (50% breakdown point) mode normalization and fast Weigher."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cupella.quant import _shortest_interval_mode_1d, delayed_normalize_runs


def test_shortest_interval_mode_recovers_loading_under_25_35_and_45_percent_asymmetric_shift() -> None:
    """Under 25% to 45% one-sided asymmetric biological shifts (where median biases up to +0.25 log2), shortest-half recovers loading within 0.06 log2."""
    rng = np.random.default_rng(202617)
    n_feat = 4000
    base_abund = rng.normal(20.0, 2.0, size=n_feat)
    true_loading = np.array([-0.6, -0.2, 0.3, 0.5], dtype=np.float64)

    for asym_frac in (0.25, 0.35, 0.45):
        n_up = int(n_feat * asym_frac)
        cols = {}
        for r, load in enumerate(true_loading):
            vals = base_abund + load + rng.normal(0.0, 0.08, size=n_feat)
            if r >= 2:
                vals[:n_up] += rng.uniform(1.8, 4.0, size=n_up)
            cols[f"run_{r}"] = vals
        prot_log2 = pd.DataFrame(cols)
        _, shifts = delayed_normalize_runs(prot_log2)
        est = np.array([shifts[f"run_{r}"] for r in range(4)])
        est -= est.mean()
        truth = true_loading - true_loading.mean()
        mae = float(np.mean(np.abs(est - truth)))
        assert mae < 0.06, f"Mode failed under {asym_frac:.0%} asymmetric shift: mae={mae:.4f}, est={est}, truth={truth}"


def test_shortest_interval_mode_is_affine_equivariant_and_unbiased_on_replicates() -> None:
    """Affine equivariance (mode(a*x + b) == a*mode(x) + b for a > 0) and low RMSE across replicate draws."""
    rng = np.random.default_rng(42)
    x = rng.normal(1.25, 0.05, size=3000)
    m0 = _shortest_interval_mode_1d(x)
    m1 = _shortest_interval_mode_1d(2.5 * x - 3.7)
    assert abs(m1 - (2.5 * m0 - 3.7)) < 1e-11
    errs = [_shortest_interval_mode_1d(rng.normal(0.0, 0.04, size=4000)) for _ in range(30)]
    assert float(np.sqrt(np.mean(np.square(errs)))) < 0.015

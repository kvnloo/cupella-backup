"""Which rows are right, learned from which rows are targets (target_law.hpp)."""
from __future__ import annotations

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella.fdr import group_cv_rescore, multi_knockoff_qvalues

M = 3


def _sample(rng: np.random.Generator, n_pairs: int, share: float, apart: float = 4.0, noise: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Winners among a target and its three decoys: scores of chance rows are normal; a right target adds `apart` in all over three columns."""
    right = rng.random(n_pairs) < share
    x = rng.normal(size=(n_pairs, M + 1, 3 + noise))
    x[right, 0, :3] += apart / np.sqrt(3.0)
    first = x[..., 0] + 0.3 * x[..., 1]
    won = first.argmax(axis=1)
    rows = np.arange(n_pairs)
    return x[rows, won].astype(np.float32), first[rows, won], won == 0, rows.astype(np.int64), right & (won == 0)


def _judge(x: np.ndarray, first: np.ndarray, target: np.ndarray, rows: np.ndarray | None = None, threads: int = 2) -> ext.TargetJudge:
    return ext.TargetJudge(x, first, np.arange(len(first), dtype=np.int32) if rows is None else rows.astype(np.int32), target.astype(np.uint8), float(M), threads)


def _calls(score: np.ndarray, target: np.ndarray, pair: np.ndarray, level: float = 0.01) -> np.ndarray:
    q, won = multi_knockoff_qvalues(score, target, pair, M)
    return won & target & (q <= level)


def test_the_odds_are_those_of_being_right() -> None:
    rng = np.random.default_rng(1)
    x, first, target, pair, right = _sample(rng, 40_000, 0.15)
    score, told = group_cv_rescore(x, first, target, pair, M)
    likely = 1.0 / (1.0 + np.exp(-score))
    assert told["used_rescoring"] and told["converged"]
    assert abs(likely[target].sum() / right.sum() - 1.0) < 0.05
    for low, high in ((0.05, 0.3), (0.3, 0.7), (0.7, 0.95)):
        some = target & (likely > low) & (likely <= high)
        assert some.sum() > 100 and abs(right[some].mean() - likely[some].mean()) < 0.06
    called = _calls(score, target, pair)
    assert called.sum() > 1.15 * _calls(first, target, pair).sum() and (~right[called]).mean() < 0.02


def test_it_learns_where_no_row_is_sure() -> None:
    rng = np.random.default_rng(2)
    x, first, target, pair, right = _sample(rng, 20_000, 0.01)
    assert _calls(first, target, pair).sum() == 0
    called = _calls(group_cv_rescore(x, first, target, pair, M)[0], target, pair)
    assert called.sum() > 60 and right[called].mean() > 0.95


@pytest.mark.parametrize("n_pairs", [40, 400, 4_000])
def test_nothing_is_called_where_nothing_is_right(n_pairs: int) -> None:
    for seed in range(12):
        x, first, target, pair, _ = _sample(np.random.default_rng([3, n_pairs, seed]), n_pairs, 0.0)
        score, _ = group_cv_rescore(x, first, target, pair, M)
        assert np.isfinite(score).all() and _calls(score, target, pair).sum() == 0


def test_the_odds_stay_finite_where_no_decoy_comes_near_the_targets() -> None:
    rng = np.random.default_rng(4)
    x, first, target, _, right = _sample(rng, 3_000, 0.9, apart=60.0)
    x[:, 3] = target                                          # and a column that says it all
    judge = _judge(x, first, target)
    score = judge.score(x, first, np.arange(len(first), dtype=np.int32), 2)
    assert judge.converged and np.abs(score).max() < 1e3
    assert score[right].min() > score[~target].max()


def test_columns_without_a_say_fade_away() -> None:
    rng = np.random.default_rng(5)
    x, first, target, pair, _ = _sample(rng, 6_000, 0.1, noise=0)
    more = np.hstack([x, rng.normal(size=(len(x), 60)).astype(np.float32)])
    few, many = (_calls(group_cv_rescore(z, first, target, pair, M)[0], target, pair).sum() for z in (x, more))
    assert many > 0.8 * few > 200


def test_threads_change_no_bit_and_order_and_units_nothing_that_matters() -> None:
    rng = np.random.default_rng(7)
    x, first, target, _, _ = _sample(rng, 9_000, 0.1)
    x[::50, 4] = np.nan
    every = np.arange(len(first), dtype=np.int32)
    one = _judge(x, first, target, threads=1).score(x, first, every, 1)
    assert np.isfinite(one).all() and (_judge(x, first, target, threads=5).score(x, first, every, 7) == one).all()
    order = rng.permutation(len(first))
    assert np.allclose(_judge(x, first, target, order).score(x, first, every, 1), one, atol=1e-3)
    y = x * np.logspace(-3, 3, x.shape[1], dtype=np.float32) + 5.0
    assert np.allclose(_judge(y, 100.0 * first - 3.0, target).score(y, 100.0 * first - 3.0, every, 1), one, atol=2e-2)


def test_bad_input_is_refused() -> None:
    x, first, target, _, _ = _sample(np.random.default_rng(8), 50, 0.1)
    with pytest.raises(ValueError):
        ext.TargetJudge(x, first[:-1], np.arange(10, dtype=np.int32), target.astype(np.uint8), 3.0)
    with pytest.raises(IndexError):
        ext.TargetJudge(x, first, np.array([50], dtype=np.int32), target.astype(np.uint8), 3.0)
    with pytest.raises(ValueError):
        _judge(x, first, target).score(x[:, :2], first, np.arange(5, dtype=np.int32))

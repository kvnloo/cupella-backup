"""Peptides that differ from the true one in a residue or two: errors that no decoy shows."""
from __future__ import annotations

import numpy as np
import pytest

import cupella
from cupella import relatives
from test_mixture import C13, MASS, _acquisition, _fasta, _fragments, _Mzml, _peptides

DEAMIDATED = MASS["D"] - MASS["N"]
SWAPS = {("S", "A"): "AS", ("A", "S"): "SA", ("T", "S"): "ST", ("S", "T"): "TS", ("V", "L"): "LV", ("L", "V"): "VL", ("A", "G"): "GA", ("G", "A"): "AG", ("D", "E"): "ED", ("E", "D"): "DE"}


def _near_copy(rng: np.random.Generator, seq: str) -> str | None:
    """Another species' form of a peptide: two residues exchanged as evolution does, with the same mass in all."""
    at = [(i, j) for i in range(len(seq) - 1) for j in range(i + 1, len(seq) - 1) if (seq[i], seq[j]) in SWAPS]
    if not at:
        return None
    i, j = at[int(rng.integers(len(at)))]
    a, b = SWAPS[seq[i], seq[j]]
    return seq[:i] + a + seq[i + 1:j] + b + seq[j + 1:]


@pytest.fixture(scope="module")
def sample(tmp_path_factory: pytest.TempPathFactory):
    d = tmp_path_factory.mktemp("relatives")
    rng = np.random.default_rng(11)
    peptides = _peptides(rng, 3600)
    present, absent = peptides[::3], [p for k, p in enumerate(peptides) if k % 3]
    run, truth = _acquisition(rng, present, 2400, 0.0)
    return {"dir": d, "rng": rng, "present": present, "absent": absent, "truth": truth, "mzml": run.write(d / "a.mzML")}


def _called(result, truth: dict[int, list[str]]) -> tuple[int, int]:
    p = result.psms[result.psms["is_target"] & (result.psms["spectrum_q"] <= 0.01)]
    right = sum(s in truth[k] for k, s in zip(p["scan_num"].tolist(), p["sequence"].tolist()))
    return right, len(p) - right


def test_another_species_near_copies_are_not_called_and_right_ones_are(sample) -> None:
    d, rng = sample["dir"], sample["rng"]
    # Of the sample's peptides the other proteome holds a fifth as they are and a near copy of all others that allow one.
    copies = [p if k % 5 == 0 else _near_copy(rng, p) for k, p in enumerate(sample["present"])]
    others = sorted({p for p in copies if p is not None}) + sample["absent"]
    foreign = cupella.search([str(sample["mzml"])], fasta=str(_fasta(d / "foreign.fasta", [others[k] for k in rng.permutation(len(others))])), threads=2)
    right, wrong = _called(foreign, sample["truth"])
    assert right > 380 and wrong < 0.1 * right             # 1,484 near copies are called if nobody weighs them
    own = cupella.search([str(sample["mzml"])], fasta=str(_fasta(d / "own.fasta", [p for k in range(0, 3600, 3) for p in (sample["present"][k // 3], *sample["absent"][2 * (k // 3):2 * (k // 3) + 2])])), threads=2)
    right, wrong = _called(own, sample["truth"])
    assert right > 2000 and wrong < 0.012 * right
    p = own.psms[own.psms["is_target"] & (own.psms["spectrum_q"] <= 0.01)]
    assert float(p["relative"].mean()) < 0.003
    (told,), (told_foreign,) = ([v["relatives"] for v in r.diagnostics["calibration"].values()] for r in (own, foreign))
    assert told["exchanged"] < 0.05 < 0.3 < told_foreign["exchanged"]


def test_a_lost_amide_is_told_and_costs_no_match(tmp_path) -> None:
    rng = np.random.default_rng(12)
    peptides = _peptides(rng, 2400)
    present = peptides[::2]
    # At this mass, and with errors of 5 ppm, a search takes the gain of 0.984 Da for an isotope.
    lost = {p: p.index("N") for p in present if "N" in p[:-1] and sum(MASS[c] for c in p) > 1600.0}
    run, truth = _Mzml(), {}
    for k in range(1800):
        p, z = present[int(rng.integers(len(present)))], int(rng.choice([2, 3]))
        delta = np.zeros(len(p))
        if p in lost:
            delta[lost[p]] = DEAMIDATED
        fmz, share, pmz = _fragments(p, z, delta)
        rt, ions, pmz = 3 + 50 * k / 1800, int(np.exp(rng.normal(4.8, 0.6))) + 60, pmz * (1 + rng.normal(0, 5) * 1e-6)
        run.survey(rt, np.concatenate([rng.uniform(350, 1500, 200), pmz + np.arange(4) * C13 / z]), np.concatenate([rng.exponential(60, 200), ions * 40 * np.array([1.0, 0.7, 0.3, 0.1])]))
        n = rng.multinomial(ions, share)
        run.fragment(rt + 0.003, float(pmz), z, 0.7, np.concatenate([rng.uniform(150, 1800, 60), fmz[n > 0] * (1 + rng.normal(0, 3, int((n > 0).sum())) * 1e-6)]), np.concatenate([rng.exponential(1.2, 60), n[n > 0] * 10.0]))
        truth[len(run.spectra)] = [p]
    result = cupella.search([str(run.write(tmp_path / "a.mzML"))], fasta=str(_fasta(tmp_path / "db.fasta", peptides)), threads=2)
    p = result.psms[result.psms["is_target"] & (result.psms["spectrum_q"] <= 0.01)]
    right = np.array([s in truth[k] for k, s in zip(p["scan_num"].tolist(), p["sequence"].tolist())])
    was = np.array([s in lost for s in p["sequence"]]) & right
    planted = sum(t[0] in lost for t in truth.values())
    assert planted > 150 and was.sum() > 0.5 * planted
    assert float(p["deamidated"][was].median()) > 0.9 and float(p["deamidated"][right & ~was].mean()) < 0.05


def _weights(rng: np.random.Generator, n: int, there: np.ndarray, another: np.ndarray) -> np.ndarray:
    return np.column_stack([np.zeros(n), np.full((n, 2), -np.inf), there, there - 3.0, another, another - 3.0, np.full(n, 0.02), np.full(n, 0.3)])


def test_ratios_are_believed_as_far_as_another_peptides_allow() -> None:
    rng = np.random.default_rng(13)
    n, run, sure = 6000, np.repeat([0, 1], 3000), np.ones(6000, dtype=bool)
    there, another = rng.normal(-6.0, 5.0, n), rng.normal(-6.0, 5.0, n)
    exchanged = (run == 1) & (rng.random(n) < 0.3)
    there[exchanged] = rng.normal(25.0, 8.0, int(exchanged.sum()))
    found = relatives.doubts(_weights(rng, n, there, another), sure, run, 2)
    assert float(found.relative[run == 0].sum()) < 10 and float(found.relative[exchanged].mean()) > 0.9
    assert found.info[0]["exchanged"] < 0.01 < 0.1 < found.info[1]["exchanged"]
    assert (found.lower(np.full(n, 5.0)) <= 5.0).all()
    # Without anything to compare with, nothing is doubted.
    nothing = relatives.doubts(_weights(rng, n, there, np.full(n, np.nan)), sure, run, 2)
    assert float(nothing.relative.max()) < 1e-12 and nothing.info == [{}, {}]


def test_q_values_with_relatives_rise_and_stay_in_order() -> None:
    rng = np.random.default_rng(14)
    score, is_target = np.round(rng.normal(0.0, 2.0, 5000), 2), rng.random(5000) < 0.8
    q = np.interp(-score, [-6.0, 6.0], [0.0, 0.5])
    relative = np.where(rng.random(5000) < 0.05, 0.6, 0.0)
    more = relatives.with_relatives(q, score, is_target, relative)
    order = np.argsort(-score, kind="stable")
    assert (more >= q - 1e-12).all() and (np.diff(more[order]) >= -1e-12).all()
    assert np.array_equal(relatives.with_relatives(q, score, is_target, np.zeros(5000)), q)

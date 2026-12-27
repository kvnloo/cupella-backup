# CUPELLA

**Zero-tuning, CPU-native proteomics search and quantification for DDA, DIA, library-free DIA, PTM localization, TMT, and 4D timsTOF.**

CUPELLA replaces dataset-specific heuristics with one unified statistical engine built in C++20 and Python. Every mass tolerance, retention-time model, ion-mobility window, fragment competition threshold, protein prior, near-copy substitution screen, and cross-run transfer probability is learned directly from the data under strict out-of-fold Multi-Knockoff+ (`m = 3`) error control.

![CUPELLA 0.15.0 vs 0.14.0: DDA gains and error, searches against another species, DIA and multi-run identifications, phosphosites, false calls and repeatability](figures/fig1_identification_calibration.png)

![CUPELLA 0.15.0 vs 0.14.0: run time, peak memory, protein ratios, one assumed rate varied a hundredfold, negative controls and repeatability](figures/fig2_quantification_blind.png)

## What Is New in 0.15.0

- **-51% to -67% fewer wrong-species disjoint DDA PSMs in 3 of 6 wrong-species searches with zero same-species false triggers:** BLOSUM62 1- and 2-substitution screening (`relatives.py`, `relatives.hpp`) guarded by a finite-sample Sanov binomial KL bound cuts non-fully-tryptic absent-species disjoint PSMs on HeLa vs *Arabidopsis* (310 to 151), human vs yeast (403 to 133), and human vs *S. pombe* (373 to 133) while staying at 0.0 false exchange fraction across all 11 open DDA runs. Where Sanov KL stays at 0.0, `ecoli_vs_human` disjoint PSMs moved 138 to 340 (0 to 0 PGs) and `ttof_vs_yeast` moved 153 to 158.
- **11 / 11 open DDA runs up (+0.34% to +5.76%):** Deterministic C++20 3-fold isotonic `TargetJudge` competition lifts 1%-FDR PSMs on every open DDA benchmark — led by TripleTOF (`ttof_guot026` +5.76%, `ttof_petrik005` +3.10%, `ttof_guot002` +2.16%, `ttof_plasma008` +1.68%, detected as DDA) — adding +9 to +80 protein groups across 7 of 11 runs (10 of 11 gain at least 1; HYE loses 3, 7,074 to 7,071). Entrapment PSMs rise from 800 to 1,041 (+30%) over the 11 runs while all accepted PSMs rise 1.1%; the PSM error rises in 10 of 11 runs, to at most 1.07%, and the peptide error in 9 of 11, to at most 0.81%.
- **+54.1% low-input timsTOF precursors, 1.57x faster & up to -8.11 GiB lower peak RAM:** Two-look direct DIA with 3-fold OOF Round-0 RT calibration, uncapped empirical library training, and eager memory release lifts single-run low-input timsTOF from 5,160 to 7,950 precursors (1,252 to 1,665 PGs, -2.60 GiB RAM), speeds up 2-run low-input timsTOF by 1.43x (-8.11 GiB RAM, +72 PGs), cuts plasma library-free RAM by -1.73 GiB, and lifts precursors on 12 / 13 library-free DIA benchmarks (10 / 13 lifting both precursors and PGs).
- **Clean null controls & PTM gains:** Zero false calls on 11x depth ramp, 13.19M-row shuffled human DIA library, thread invariance (1t vs 8t), *P. furiosus* wrong-species searches (4/4) and human vs *E. coli*, +10 Th shifted-window Astral (293,271 windows), 3-size structureless noise, and 3-size synthetic small-run noise controls; DIAphos 1%-FLR sites rise 1,497 to 1,507 (eFDP 1.53% to 1.02%) and PXD007058 pool2 rises +16 sites (3.8x faster, unmodified yeast 0 to 0).

## Quick Start

```bash
pip install cupella
```

```python
import cupella

# Library-free DIA or DDA (acquisition mode auto-detected, including 300-window Astral)
res = cupella.search(["run1.mzML", "run2.mzML"], fasta="proteome.fasta", threads=8)

# Library-based DIA (including Bruker timsTOF .d folders)
lib = cupella.load_tsv_library("library.tsv", n_threads=8)
res = cupella.search(["run1.d", "run2.d"], library=lib, threads=8)

print(res.psms.head())
print(res.protein_matrix.head())
```

## Wrong-Species Near-Copy DDA Screening (0.14.0 -> 0.15.0)

All paired runs executed on Google Cloud Spot (`c3d-standard-60` / `c3d-highmem-16`, 64 GiB cgroup cap, 8 threads per search), compiled with exact `setup.py` flags (`-ffp-contract=off`, no `-march=native`), with inputs staged to local NVMe and alternating run order. "Disjoint PSMs" count 1%-FDR PSMs whose peptide (`I=L`) does not occur as a fully tryptic peptide in the sample's true proteome.

| Wrong-Species DDA Benchmark | Disjoint PSMs (0.14.0 -> 0.15.0) | All 1% PSMs | 1% Protein Groups | Wall Time (s) |
|---|---:|---:|---:|---:|
| HeLa vs Arabidopsis | 310 -> 151 | 976 -> 840 | 177 -> 175 | 23.5 -> 30.6 |
| Human vs Yeast | 403 -> 133 | 2,702 -> 2,674 | 121 -> 134 | 24.7 -> 33.0 |
| Human vs S. pombe | 373 -> 133 | 3,071 -> 3,229 | 152 -> 142 | 23.8 -> 32.0 |
| Human vs E. coli | 0 -> 0 | 0 -> 0 | 0 -> 0 | 6.6 -> 11.9 |
| E. coli vs Human | 138 -> 340 | 161 -> 415 | 0 -> 0 | 17.8 -> 21.9 |
| TripleTOF vs Yeast | 153 -> 158 | 432 -> 474 | 73 -> 86 | 16.4 -> 28.7 |

## Open DDA Benchmarks (0.14.0 -> 0.15.0)

| Open DDA Benchmark | 1% PSMs (0.14.0 -> 0.15.0) | 1% Peptides | 1% Protein Groups | Wall Time (s) |
|---|---:|---:|---:|---:|
| TripleTOF GuoT026 | 12,840 -> 13,580 | 7,803 -> 8,160 | 3,617 -> 3,681 | 36.7 -> 45.5 |
| TripleTOF Petrik005 | 16,862 -> 17,385 | 6,961 -> 7,136 | 3,515 -> 3,540 | 48.0 -> 67.7 |
| TripleTOF GuoT002 | 37,673 -> 38,485 | 24,188 -> 24,788 | 3,081 -> 3,161 | 50.3 -> 66.8 |
| TripleTOF Plasma 008 (DDA) | 15,915 -> 16,183 | 4,459 -> 4,606 | 301 -> 310 | 37.2 -> 55.5 |
| HeLa 4h | 86,450 -> 87,764 | 48,842 -> 49,696 | 5,050 -> 5,077 | 58.6 -> 72.7 |
| Orbitrap Human 01 | 172,512 -> 173,094 | 49,477 -> 49,946 | 5,118 -> 5,127 | 71.1 -> 87.8 |
| Yeast 2 fmol | 12,668 -> 12,884 | 8,785 -> 8,979 | 1,822 -> 1,823 | 9.4 -> 10.7 |
| HeLa 2h (DDA) | 65,736 -> 66,546 | 37,049 -> 37,582 | 4,726 -> 4,760 | 50.9 -> 61.3 |
| Orbitrap HYE B02 | 169,372 -> 170,070 | 57,095 -> 57,651 | 7,074 -> 7,071 | 78.3 -> 95.4 |
| Orbitrap E. coli 01 | 46,110 -> 46,631 | 10,953 -> 11,106 | 1,453 -> 1,460 | 21.5 -> 26.4 |
| Yeast 50 fmol | 8,994 -> 9,131 | 5,694 -> 5,792 | 1,050 -> 1,052 | 8.6 -> 10.0 |

## Low-Input timsTOF, Library-Free DIA & Multi-Run Cohorts (0.14.0 -> 0.15.0)

Multi-run DIA precursors are counted here by peptide sequence and charge, with modified forms together; 0.14.0 counted them separately, so the two releases' multi-run tables differ (both versions are counted identically here). Single-run rows show total 1% precursors; the 2-run timsTOF row shows the 2-run sum; multi-run cohort rows labeled `(complete)` show precursors found in every run.

| Benchmark | 1% Precursors (0.14.0 -> 0.15.0) | 1% Protein Groups | Peak RAM (MiB) | Wall Time (s) |
|---|---:|---:|---:|---:|
| Low-input timsTOF (1-run free) | 5,160 -> 7,950 | 1,252 -> 1,665 | 34744.6 -> 32086.3 | 2407.8 -> 1538.1 |
| Low-input timsTOF (2-run free sum) | 19,291 -> 20,229 | 2,015 -> 2,087 | 44308.0 -> 36000.8 | 4755.5 -> 3330.4 |
| Plasma DIA (1-run free) | 5,814 -> 5,716 | 391 -> 375 | 13335.8 -> 11567.5 | 540.7 -> 483.4 |
| ZenoTOF DIA (1-run free) | 80,707 -> 80,718 | 8,251 -> 8,248 | 11886.5 -> 12694.4 | 502.8 -> 517.1 |
| HeLa 2h (DIA free) | 101,209 -> 102,838 | 6,499 -> 6,571 | 12289.8 -> 14047.5 | 549.6 -> 657.5 |
| Mouse cortex (DIA free) | 109,489 -> 110,523 | 6,998 -> 7,015 | 11618.4 -> 11327.7 | 673.8 -> 671.3 |
| Orbitrap Astral (1-run DIA free) | 113,451 -> 114,548 | 10,534 -> 10,638 | 16562.0 -> 16109.5 | 371.0 -> 394.2 |
| HeLa 2h (DIA library) | 74,231 -> 74,306 | 6,607 -> 6,614 | 8291.8 -> 8138.0 | 156.8 -> 166.9 |
| Orbitrap AIF 6-run HYE (DIA complete) | 73,899 -> 74,773 | 9,421 -> 9,492 | 12722.6 -> 12738.8 | 1959.9 -> 2050.6 |
| Orbitrap Astral 6-run HYE (DIA complete) | 104,427 -> 104,874 | 11,805 -> 11,893 | 18610.0 -> 18967.6 | 2356.0 -> 2481.3 |
| Exploris 4-run HYE (DIA lib complete) | 49,950 -> 49,813 | 8,002 -> 8,049 | 5998.8 -> 6028.1 | 542.4 -> 580.6 |
| Orbitrap QE 6-run HYE (DDA complete) | 55,324 -> 56,350 | 8,918 -> 8,876 | 6118.5 -> 6243.2 | 438.1 -> 574.5 |
| Orbitrap Astral 6-run HYE (DDA complete) | 46,358 -> 47,086 | 6,823 -> 6,923 | 8303.5 -> 8613.1 | 602.7 -> 744.1 |

## Calibration, PTM & Null Controls (0.14.0 -> 0.15.0)

| Control / Stress Test | Key Metric (0.14.0 -> 0.15.0) | Result |
|---|---:|---|
| PXD007058 synthetic phosphopeptides (pool2) | 221 -> 237 1%-FLR sites | +46 PSMs, 3.8x faster; unmodified yeast 0 -> 0 |
| DIAphos 15-min phosphoproteomics | 1,497 -> 1,507 1%-FLR sites | eFDP 1.53% -> 1.02%, 5%-FLR 2,105 -> 2,121, -339 MiB RAM |
| Null-MBR absent-species transfer (HYE + HeLa) | Yeast 0.82 -> 0.75% | E. coli 0.47 -> 0.47%, entrapment in HeLa 16 -> 18 |
| 5-seed decoy repeatability (SWATH / E. coli / Yeast) | SWATH flips 20.6 -> 19.5% | E. coli PG flips 7.86 -> 8.33%, Yeast PSM 14.66 -> 15.27% |
| Clean null classes (depth, shuffle, wrong-sp, noise) | 0 -> 0 false calls | 11x ramp, 13.19M shuffle, P. furiosus (4/4), +10 Th Astral, 3-size noise & small-run noise |
| 100x `_USUAL` sweep (`0.001..0.1`, 5 runs) | 173,094 -> 173,094 PSMs | Total PSMs <= 1.9% (0.00% same-species); absent-peptide PSMs move up to 14% (yeast 131–152, pombe 133–142, arab 143–151), all 51%–67% below 0.14.0 |

## Limitations

- **Near-copy boundary on `ecoli_vs_human` & `ttof_vs_yeast`:** Disjoint PSMs moved 138 to 340 (65 to 193 peptides, 0 to 0 PGs) on `ecoli_vs_human` and 153 to 158 on `ttof_vs_yeast` where Sanov KL held `rel_exchanged = 0.0`, while Arabidopsis (-51.3%), Yeast (-67.0%), and *S. pombe* (-64.3%) dropped sharply.
- **DDA wall-time overhead:** Across `TargetJudge` and the near-copy screen combined, DDA runtime adds 1.3 to 19.7 s on single-run open DDA, up to +80% on wrong-species DDA, and +23% to +31% on 6-run DDA cohorts.
- **Plasma sensitivity vs RAM & shared spreads:** On `pb_plasma1`, peak RAM drops -1.73 GiB and runtime drops 11% while 1% precursors move 5,814 to 5,716 (-1.7%) and PGs move 391 to 375. Across the 5 HYE cohorts, shared-protein IQRs widened on 10 of 15 species-cohort pairs, and `hela_own` adds +1.72 GiB peak RAM while adding +1,629 precursors and +72 PGs.
- **Batch-process memory accounting:** Multi-dataset batch tasks (`relatives_wrong_species_a`, `relatives_wrong_species_b`, `dda_open_part1..3`, `dia_lib_core4`, `dia_own_swath_ecoli_seed5`, `pb_single1_astral1_aif1`, `ptm_pxd007058_and_unmod`, `diaphos`, `null_mbr_and_tims4`, `swath_and_yeast_5seed`, `nulls_all5_and_lowinput_blanks`) report batch subprocess peak RSS rather than isolated single-run RSS.

## Documentation

- [Method & source map](METHOD.md)
- [Claims & limitations](CLAIM.md)
- [Constant audit](C3_CONSTANT_AUDIT.md)
- [Changelog](CHANGELOG.md)

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

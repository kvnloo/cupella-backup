# CUPELLA

**Zero-tuning, CPU-native proteomics search and quantification for DDA, DIA, library-free DIA, PTM localization, TMT, and 4D timsTOF.**

CUPELLA replaces dataset-specific heuristics with one unified statistical engine built in C++20 and Python. Every mass tolerance, retention-time model, ion-mobility window, fragment competition threshold, protein prior, and cross-run transfer probability is learned directly from the data under strict out-of-fold Multi-Knockoff+ (`m = 3`) error control.

![CUPELLA 0.14.0 Plate 1: Multi-Run Completeness, Shared-Protein Ratios, Error Control, and Single-Run Parity](figures/fig1_identification_calibration.png)

![CUPELLA 0.14.0 Plate 2: Wall Time, Peak Memory, Cohort Scaling, Null Controls, and 5-Seed Repeatability](figures/fig2_quantification_blind.png)

## What Is New in 0.14.0

- **+14.9% to +39.2% more 100%-complete DIA precursors:** A pair-symmetric, leave-one-run-out empirical-Bayes precursor prior (`RunsPrior`), monotone top-8 RT alignment, and fragment-share shrinkage boost 100%-complete precursors across Exploris 4-run (+34.6%), Orbitrap AIF 6-run (+39.2%), Orbitrap Astral 6-run (+36.4%), and 4D timsTOF dia-PASEF (+14.9%) and raise 100%-complete proteins by +5.6% to +26.9%, tightening Human shared-protein IQR in all 5 HYE cohorts (-3% to -59%).
- **+35.5% to +38.3% more 100%-complete DDA precursors & -24.2% to -59.5% tighter shared-protein IQRs:** Peak-climbing `M..M+3` MS1 apex quantification and shifted-nucleon (`+11, -7, +19`) cross-run transfer lift apples-to-apples 100%-complete DDA precursors by +35.5% on QE 6-run (40,860 to 55,364) and +38.3% on Astral 6-run (33,572 to 46,423), tightening shared-protein MaxLFQ IQRs across all 3 species (-24.2% to -59.5%) while cutting peak RAM by -17.2% (QE) and -25.5% (Astral).
- **Lower cohort & single-run peak memory:** 12-run HeLa DIA peak RAM drops 39.4% (12.15 to 7.36 GiB) with a 7–17x smaller marginal RAM slope beyond 4 runs (4->12: 516.6 to 30.0 MiB/run [17.2x here, 6.8x–12.2x in earlier sessions]; 1->4 is 1.2x). Cohort RAM is lower across 5 of 6 cohorts (-4.0% to -25.5%, timsTOF +0.1% here, -1.6% to +1.1% across earlier sessions), and single-run DIA peak RAM ranges from +0.9% (phospho plain library) to -20.2% (SWATH library; E. coli -6.6% with a library and -2.1% without).
- **Exact null control across all 4 clean null classes:** 11x depth ramp, 13.19M-row shuffled human DIA library, thread invariance (1t vs 8t), disjoint wrong-species searches (DDA, DIA, timsTOF), +10 Th shifted-window Astral (293,271 windows), and 3-size structureless noise all return 0 false discoveries at 1% FDR.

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

## Multi-Run Completeness, Quantification & Memory (0.13.0 -> 0.14.0)

All paired runs executed in fresh isolated subprocesses on Google Cloud Spot `c3d-standard-60` (60 vCPU, 64 GiB cap) and `c3d-highmem-16` (16 vCPU, 64 GiB / 96 GiB cap) VMs (8 threads per run), compiled with exact `setup.py` flags (`-ffp-contract=off`, no `-march=native`), with all inputs pre-staged to local NVMe and execution order alternated across tasks. AIF, Astral, QE DDA, and Astral DDA cohorts each use 6 distinct recordings; Mean Jaccard averages all pairs (including cross-mixture pairs). DDA completeness uses the exact same precursor key `(sequence, charge, mods)` on both versions (MS2-only counts match identically: 40,860 QE, 33,572 Astral).

| Multi-Run Cohort | Complete Precursors (100% Runs) | Mean Jaccard (All Pairs) | Complete Proteins (100% Runs) | Shared Human IQR (log2) | Peak RAM (MiB) | Wall Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Exploris 4-run HYE (DIA lib) | 39,689 -> 53,419 | 0.7528 -> 0.8891 | 5,066 -> 6,220 | 0.1985 -> 0.1815 | 6200.5 -> 5951.8 | 515.6 -> 530.0 |
| Orbitrap AIF 6-run HYE (DIA free) | 52,207 -> 72,652 | 0.7000 -> 0.8235 | 6,388 -> 8,105 | 0.1193 -> 0.1155 | 14893.8 -> 12867.7 | 1836.7 -> 1963.5 |
| Orbitrap Astral 6-run HYE (DIA free) | 78,969 -> 107,737 | 0.7618 -> 0.8940 | 7,459 -> 9,428 | 0.1361 -> 0.1287 | 21093.5 -> 18388.0 | 2165.1 -> 2340.7 |
| timsTOF 4-run dia-PASEF (DIA lib) | 57,003 -> 65,470 | 0.8638 -> 0.9498 | 6,311 -> 6,667 | n/a | 11160.1 -> 11167.5 | 451.6 -> 573.6 |
| Orbitrap QE 6-run HYE (DDA) | 40,860 -> 55,364 | 0.6465 -> 0.7421 | 5,548 -> 6,253 | 0.4047 -> 0.1638 | 7262.3 -> 6014.5 | 345.0 -> 440.4 |
| Orbitrap Astral 6-run HYE (DDA) | 33,572 -> 46,423 | 0.6672 -> 0.7766 | 4,226 -> 4,579 | 0.2124 -> 0.1609 | 10936.7 -> 8149.2 | 574.4 -> 603.7 |

## Single-Run DIA & DDA Benchmarks (0.13.0 -> 0.14.0)

All 13 single-run searches keep identical protein groups and accept counts move by at most 1 (phospho plain library 677 -> 676).

| Benchmark | 1% Precursors / PSMs | 1% eFDP (%) | 1% Protein Groups | PG eFDP (%) | Peak RAM (MiB) | Wall Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| HeLa 2h (DIA lib) | 74,231 -> 74,231 | 0.180 -> 0.180 | 6,607 -> 6,607 | 2.452 -> 2.452 | 6340.8 -> 5661.0 | 149.1 -> 160.1 |
| Mouse cortex (DIA lib) | 79,306 -> 79,306 | 0.159 -> 0.159 | 7,090 -> 7,090 | 1.817 -> 1.817 | 6337.5 -> 5424.8 | 172.5 -> 178.1 |
| SWATH kidney (DIA lib) | 21,962 -> 21,962 | 0.209 -> 0.209 | 2,599 -> 2,599 | 0.919 -> 0.919 | 7366.6 -> 5876.0 | 211.3 -> 211.2 |
| E. coli 6-frag (DIA lib) | 11,102 -> 11,102 | 0.488 -> 0.488 | 1,561 -> 1,561 | 4.141 -> 4.141 | 3584.8 -> 3348.1 | 30.6 -> 30.7 |
| HeLa 2h (DIA free) | 101,209 -> 101,209 | 0.022 -> 0.022 | 6,499 -> 6,499 | 1.648 -> 1.648 | 13040.4 -> 12426.4 | 533.2 -> 525.8 |
| Mouse cortex (DIA free) | 109,489 -> 109,489 | 0.020 -> 0.020 | 6,998 -> 6,998 | 1.052 -> 1.052 | 12523.0 -> 11611.0 | 662.5 -> 666.9 |
| SWATH kidney (DIA free) | 27,056 -> 27,056 | 0.022 -> 0.022 | 2,612 -> 2,612 | 0.687 -> 0.687 | 13653.5 -> 12080.7 | 1151.0 -> 1152.6 |
| E. coli (DIA free) | 13,099 -> 13,099 | 0.457 -> 0.457 | 1,556 -> 1,556 | 3.659 -> 3.659 | 5140.6 -> 5033.5 | 98.0 -> 91.9 |
| DIAphos 15-min (Phospho@STY) | 4,358 -> 4,358 | 1.054 -> 1.054 | 1,116 -> 1,116 | 2.055 -> 2.055 | 2688.2 -> 2661.9 | 28.1 -> 27.7 |
| DIAphos plain library | 677 -> 676 | 0.295 -> 0.295 | 219 -> 219 | 0.909 -> 0.909 | 7852.4 -> 7924.1 | 123.8 -> 122.7 |
| Yeast 2 fmol (DDA) | 12,668 -> 12,668 | 0.189 -> 0.189 | 1,822 -> 1,822 | 0.983 -> 0.983 | 1078.9 -> 1074.3 | 8.9 -> 9.3 |
| Orbitrap E. coli (DDA) | 46,110 -> 46,110 | 0.338 -> 0.338 | 1,453 -> 1,453 | 3.914 -> 3.914 | 2000.9 -> 2022.3 | 17.8 -> 21.3 |
| TripleTOF human (DDA) | 37,673 -> 37,673 | 0.318 -> 0.318 | 3,081 -> 3,081 | 1.929 -> 1.929 | 2867.2 -> 2901.4 | 48.4 -> 48.6 |

## Calibration, Scaling & Null Controls (0.13.0 -> 0.14.0)

| Control / Stress Test | Key Metric (0.13.0 -> 0.14.0) | Result |
|---|---:|---|
| 12-run HeLa DIA memory scaling (symlinked copies) | 12441.5 -> 7533.9 MiB | 7–17x smaller slope beyond 4 runs (4->12: 30.0 MiB/run [17.2x here, 6.8x–12.2x in earlier sessions]; 1->4 is 1.2x) |
| Cross-run saved-library reuse (Alpha -> Beta) | 125.3 -> 124.9 s | Like-for-like parity (2.85x faster than this session's 356 s Alpha build; 2.59x and 3.18x in earlier sessions) |
| Sparse-blank cohort (1 real + 5 blanks from 2 files) | 99.63 -> 99.88% retention | 99.88% global (from 99.63%) & 99.88% per-run (from 100.00%); 0 blank calls & quant cells |
| Null-MBR absent-species transfer (HYE + HeLa) | Yeast 0.542 -> 0.670% | E. coli 0.360 -> 0.471%, donor entrap 28.0 -> 51.6% |
| Planted-false peptides on 300 present hosts (E. coli) | 0.917 -> 0.917% scaled @ 1% | 0.590% raw, 2.49% host subset (64/64 hits) |
| Planted-false peptides on 500 present hosts (HeLa) | 0.428 -> 0.428% scaled @ 1% | 0.183% raw, 2.99% host subset (134/134 hits) |
| 5-seed decoy stability (SWATH / E. coli / Yeast DDA) | SWATH SD 62.18 -> 62.18 | Flips: 21.1% SWATH, 9.8% E. coli, 14.8% Yeast DDA |
| Clean null classes (depth, shuffle, wrong-species, noise) | 0 -> 0 false calls | 11x depth ramp, 13.19M-row shuffle, +10 Th Astral (293,271 windows) |

## Limitations

- **Experiment-wide DIA count & runtime trade:** Fixing the experiment-wide list strictly before the cross-run second look trades -0.8% to -2.5% fewer experiment-wide DIA protein groups and 2.8% to 27.7% longer multi-run wall time (up to +27.7% QE DDA, +27.0% timsTOF) for +14.9% to +39.2% more 100%-complete precursors and lower peak RAM across 5 of 6 cohorts.
- **Yeast and E. coli fold-change scatter in DIA:** Quantifying +24% to +120% more low-abundance Yeast and E. coli proteins widens aggregate DIA log2 IQRs on those newly rescued proteins; even on shared proteins quantified in both versions, DIA shared Yeast widens +1.5% on Exploris (tightening on AIF -10% and Astral -7%) and DIA shared E. coli widens slightly across all 3 cohorts (AIF +0.008 [+3.8%], Exploris +0.007 [+1.9%], Astral +0.037 [+10.8%]). Human shared-protein IQR tightens in all 5 HYE cohorts (-3% to -59%), and both 6-run DDA cohorts tighten shared IQRs across all 3 species (-24.2% to -59.5%).
- **Donor-entrapment transfer in Null-MBR & E. coli 5%-FDR hits:** Transfer of entrapment proteins seen in either donor run moved from 7/25 (28.0%) to 16/31 (51.6%) while absent Yeast/E. coli transfer remained below 0.7% / 0.5% and overall PG eFDP improved from 2.30% to 2.09%. On the E. coli 6-fragment library search, 5%-FDR false hits rose from 74 to 85 (0.94% to 1.08%).
- **120-minute timsTOF SCP memory:** Lossless single-point fragment retention on dense 120-minute timsTOF SCP files (779M centroids) requires 68.15 GiB peak RAM and 2891 s library-free (103,383 precursors, 10,752 protein groups); low-input timsTOF (`pb_tims_low_B18`) uses 34.49 GiB (-2.91 GiB vs 0.13.0) at identical 5,160 precursors.

## Documentation

- [Method & source map](METHOD.md)
- [Claims & limitations](CLAIM.md)
- [Constant audit](C3_CONSTANT_AUDIT.md)
- [Changelog](CHANGELOG.md)

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

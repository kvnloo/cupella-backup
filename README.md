# CUPELLA

**Zero-tuning-knob proteomics search, rescoring, PTM localization, and quantification engine for DDA, DIA, library-free DIA, 4D timsTOF, and isobaric TMT.**

CUPELLA runs one unified C++20/OpenMP and Python core across Orbitrap, Astral, TripleTOF/ZenoTOF, and Bruker timsTOF `.d` acquisitions with zero dataset-specific tuning knobs, exact thread-count determinism (`1t == 8t`), and empirically calibrated Multi-Knockoff+ FDR and FLR control.

## What's New in `0.16.0`

- **Pure C++20/OpenMP `SpecAttnModel` (`spec_attn.hpp`) with zero-`libm` register-blocked `64×6` AVX-512 GEMM:** Lifts library-free DIA across **12 of 13** cohorts by **+73 to +2,074** distinct 1% precursors and **11 of 13** cohorts on 1% protein groups (`low_input_tims1` `7,950 -> 8,151` precursors, `1,665 -> 1,795` PGs; `astral_6run` `144,968 -> 146,910` distinct precursors, `104,874 -> 105,885` complete; `Kidney, SWATH` `27,138 -> 27,522` precursors, `0.022% -> 0.007%` eFDP).
- **Rousseeuw–Leroy shortest-half (`k = n // 2 + 1`, exact 50% breakdown point) Empirical-Bayes Fisher-precision Huber IRLS cross-run normalization (`quant.py`):** Tightens unchanged Human background ratio bias **4.4× to 37.4×** across four of five multi-run cohorts — `aif_6run` (`0.0635 -> 0.0017`, 37.4×), `dda_astral_6run` (`0.0383 -> 0.0030`, 12.8×), `astral_6run` (`0.0469 -> 0.0018`, 26.1×), and `dda_qe_6run` (`0.0680 -> 0.0155`, 4.4×) — while resisting 30% tight spike-in hijacking (`0.3469 -> 0.0659` log2 bias) and tightening frustrated cycles `17.9×` (`0.7102 -> 0.0396`).
- **Exact `1/32 Da` candidate tiles (`candidate_tiles.hpp`), mass-sorted `relatives.hpp`, and full calibration hardening:** Cuts total DDA entrapment PSMs across the 9 entrapped open DDA runs by **25.9%** (`1,011 -> 749`, PSM eFDP down on `8/9` entrapped runs, max `0.92%`) while speeding up `10/11` single-run DDA searches and both 6-run DDA cohorts (`dda_astral_6run` `731.4 -> 627.8 s`, `dda_qe_6run` `535.8 -> 505.3 s`).
- **PTM localization & statistical robustness:** Exact integer `phos_on_frag` gauge invariance (`site_model.hpp`), ungrouped strictly positive `fit_weights` (`ptm.py`, lifting all 3/3 `PXD007058` pools: `213 -> 232`, `237 -> 241`, `179 -> 183` at 1% FLR, `0 -> 0` on unmodified yeast), ID-gated joint `match_error` FLR (`DIAphos` 1%-FLR eFDP `1.02% -> 0.54%`, 5%-FLR `3.60% -> 2.00%`, PGs `1,119 -> 1,130`), local-support `join_peaks`, shift-invariant 2-start 5-component `sulfate_share`, strictly out-of-fold outlier-robust dual-start `TargetJudge`, smooth $C^\infty$ $w_p^2$ protein Bayes (lowering 5-seed PG flip rate on all 3/3 cohorts), dynamic custom variable-modification RT modeling, continuous similarity-weighted `RunsPrior`, and zero-interference isobaric guards.

## Master Benchmarks (`0.15.0` vs `0.16.0`)

All paired numbers below were measured on identical hardware (Google Cloud Spot `c3d-standard-60`, 16 vCPU, 64 GiB RAM, warm local NVMe, alternating run order, exact `setup.py` flags `-O3 -ffp-contract=off`, no `-march=native`).

![CUPELLA 0.16.0 compared with 0.15.0: identifications, error, time and memory of 22 data-independent searches; identifications and error of 11 data-dependent runs; matches in searches against another species; repeatability over random seeds; negative controls](figures/fig1_identification_calibration.png)

![CUPELLA 0.16.0 compared with 0.15.0: protein ratios in five cohorts with known mixtures, precursors and proteins found in every run, simulated stress tests of the normalization, its three constants halved and doubled, and phosphosites with their error](figures/fig2_quantification_blind.png)

### Library-Free DIA & 4D timsTOF (`0.15.0 -> 0.16.0`)

`1% Precursors` reports distinct 1% precursors across the whole search (for multi-run searches, see the completeness table below).

| Dataset | 1% Precursors (0.15.0 -> 0.16.0) | 1% Protein Groups | Wall Time (s) | Peak RSS (MiB) |
|---|---|---|---|---|
| Low-input timsTOF (single-run) | 7,950 -> 8,151 | 1,665 -> 1,795 | 1478.2 -> 1783.3 | 31754.9 -> 32157.5 |
| Low-input timsTOF (2-run free) | 10,784 -> 11,079 | 2,087 -> 2,215 | 3418.2 -> 4046.0 | 35975.9 -> 36279.9 |
| Kidney, SWATH (library-free) | 27,138 -> 27,522 | 2,601 -> 2,649 | 1098.9 -> 1301.3 | 10328.1 -> 13431.3 |
| E. coli Orbitrap (library-free) | 13,103 -> 13,176 | 1,561 -> 1,566 | 98.8 -> 129.7 | 10328.1 -> 13431.3 |
| HYE, ZenoTOF (library-free) | 80,718 -> 82,792 | 8,248 -> 8,398 | 539.5 -> 678.5 | 12485.0 -> 13046.4 |
| Mouse Orbitrap (library-free) | 110,523 -> 111,779 | 7,015 -> 7,066 | 708.5 -> 967.6 | 11271.4 -> 11618.3 |
| HeLa Orbitrap (library-free) | 102,838 -> 102,996 | 6,571 -> 6,567 | 634.5 -> 837.3 | 13976.8 -> 12970.2 |
| Astral 1-run (library-free) | 114,548 -> 115,730 | 10,638 -> 10,661 | 420.3 -> 528.0 | 16116.6 -> 16262.9 |
| AIF 1-run (library-free) | 89,534 -> 90,321 | 8,701 -> 8,736 | 372.6 -> 474.5 | 16116.6 -> 16262.9 |
| Single-cell Orbitrap (library-free) | 38,912 -> 39,005 | 7,720 -> 7,779 | 280.2 -> 332.7 | 6575.8 -> 6210.7 |
| Plasma, timsTOF (library-free) | 5,716 -> 5,638 | 375 -> 386 | 512.3 -> 600.3 | 11399.8 -> 12575.8 |

### Multi-Run DIA & DDA Quantification & Completeness (`0.15.0 -> 0.16.0`)

| Cohort | Complete Precursors | 1% Protein Groups | Human Ratio Bias | Wall Time (s) |
|---|---|---|---|---|
| AIF 6-run (library-free DIA) | 74,773 -> 75,097 | 9,492 -> 9,657 | 0.0635 -> 0.0017 | 2053.8 -> 2144.5 |
| Astral 6-run (library-free DIA) | 104,874 -> 105,885 | 11,893 -> 11,870 | 0.0469 -> 0.0018 | 2464.3 -> 2657.4 |
| Exploris 4-run (library DIA) | 49,813 -> 49,858 | 8,049 -> 8,103 | 0.0134 -> 0.0183 | 565.5 -> 570.2 |
| Astral 6-run (DDA) | 47,086 -> 46,689 | 6,923 -> 6,841 | 0.0383 -> 0.0030 | 731.4 -> 627.8 |
| QE 6-run (DDA) | 56,350 -> 56,290 | 8,876 -> 8,864 | 0.0680 -> 0.0155 | 535.8 -> 505.3 |

### Open DDA Calibration & Speed (All 11 Runs, `0.15.0 -> 0.16.0`)

Across the 9 runs searched with entrapment proteins, total entrapment PSMs drop **25.9%** (`1,011 -> 749`; PSM eFDP drops in `8` of `9` runs, max `0.92%`) while total accepted PSMs across all 11 runs tighten `-1.35%` (`649,663 -> 640,905`). Both yeast runs were searched against a plain yeast FASTA (without UPS1 entrapment proteins, so entrapment eFDP is unmeasured `—` and `yeast_50fmol` counts `7,059` PSMs rather than the `9,131` with UPS1 in the `0.15.0` release table).

| Dataset | 1% PSMs (0.15.0 -> 0.16.0) | 1% Protein Groups | PSM eFDP (%) | Wall Time (s) |
|---|---|---|---|---|
| TripleTOF GuoT 002 | 38,485 -> 37,585 | 3,161 -> 3,113 | 0.48 -> 0.33 | 69.2 -> 63.8 |
| TripleTOF GuoT 026 | 13,580 -> 13,180 | 3,681 -> 3,697 | 1.07 -> 0.92 | 46.6 -> 43.0 |
| TripleTOF Petrik 005 | 17,385 -> 17,053 | 3,540 -> 3,539 | 0.94 -> 0.78 | 69.5 -> 64.9 |
| TripleTOF Plasma 008 (DDA) | 16,183 -> 15,977 | 310 -> 308 | 0.25 -> 0.28 | 54.9 -> 49.6 |
| Orbitrap Human 01 | 173,094 -> 170,247 | 5,127 -> 5,116 | 0.27 -> 0.14 | 88.0 -> 83.1 |
| HeLa 4h (DDA) | 87,764 -> 85,991 | 5,077 -> 5,092 | 0.24 -> 0.19 | 72.2 -> 70.0 |
| HeLa 2h (DDA) | 66,546 -> 65,783 | 4,760 -> 4,738 | 0.35 -> 0.27 | 61.3 -> 57.5 |
| Orbitrap HYE B02 | 170,070 -> 169,419 | 7,071 -> 7,054 | 0.23 -> 0.19 | 99.9 -> 89.4 |
| Orbitrap E. coli 01 | 46,631 -> 46,227 | 1,460 -> 1,458 | 0.41 -> 0.38 | 26.6 -> 25.3 |
| Yeast 50 fmol (plain FASTA) | 7,059 -> 6,888 | 1,058 -> 1,064 | — | 9.1 -> 9.1 |
| Yeast 2 fmol (plain FASTA) | 12,866 -> 12,555 | 1,843 -> 1,842 | — | 9.2 -> 9.1 |

### PTM Localization & Five-Class Negative Controls

- **Synthetic phosphopeptide pools (`PXD007058`) & unmodified yeast:** All 3 pools increase 1%-FLR localized sites (`pool1 213 -> 232`, `pool2 237 -> 241`, `pool3 179 -> 183`); unmodified yeast stays **`0 -> 0`** false phosphosites.
- **`DIAphos` (`r = 0.15` entrapment ratio):** ID-gated joint `match_error` FLR halves empirical localization error (`1%-FLR eFDP 1.02% -> 0.54%` on `1,507 -> 1,411` sites; `5%-FLR eFDP 3.60% -> 2.00%` on `2,121 -> 1,911` sites) while protein groups rise `1,119 -> 1,130`.
- **All 5 canonical null classes (`0` false calls):** Depth-ramp (`0 -> 0`), 13.19M-row library shuffle (`0 -> 0` diff) & `1t == 8t` (`0 -> 0` diff), all 5 *P. furiosus* wrong-species searches & `+10 m/z` shifted-window Astral (`0 -> 0`), and all 6 synthetic noise controls (`n = 250..4,000`, `0 -> 0`). Five-seed protein-group flip rate drops on all 3/3 repeatability cohorts (`Kidney, SWATH 15.15% -> 13.68%`, *E. coli* `8.33% -> 7.04%`, Yeast DDA `11.44% -> 11.24%`).

### Honest Tradeoffs & Notes

- **Library-free DIA runtime & peak memory:** Training and scoring `SpecAttnModel` adds `+17.2%` (`pb_plasma1`) to `+36.6%` (`mouse_own`) wall time on single-run library-free DIA (`+4.4%` on `aif_6run`, `+7.8%` on `astral_6run`), and raises peak memory `+30.0%` (`10.1 -> 13.1 GiB`) on `Kidney, SWATH` (shared with the `ecoli_own` grouped process), while reducing peak RSS on `hela_own` (`-0.98 GiB`) and `pb_single1` (`-365 MiB`).
- **Multi-run ratio bias tradeoffs:** Centering the 50%-breakdown shortest-half mode tightly on the unchanged Human majority (`0.0017–0.0183` log2 bias across all five cohorts) moves *E. coli* median ratio bias slightly further from truth in `4 of 5` cohorts (`aif_6run 0.130 -> 0.182`, `astral_6run 0.409 -> 0.509`, `dda_qe_6run 0.493 -> 0.522`, `dda_astral_6run 0.218 -> 0.249`, while `exploris4` moves `0.485 -> 0.482`), shifts `aif_6run` Yeast bias `0.0029 -> 0.0640`, and shifts `exploris4` Human bias `0.0134 -> 0.0183`. Above 50% shifted features, any 50%-breakdown estimator breaks down (`~2.4–2.5` log2 bias at 55%+).
- **Calibration & cross-species notes:** Stratified `with_relatives` activates lightly on `orb_human01` (`0.0 -> 0.4%` exchanged, accounting for `115` of the `262` fewer entrapment PSMs), while wrong-species absent-peptide PSMs fall in `5` of `6` searches and rise in none (`human_vs_yeast 133 -> 124`, `human_vs_pombe 133 -> 130`, `hela_vs_arabidopsis 151 -> 135`, `ttof_vs_yeast 158 -> 103`, `ecoli_vs_human_entrap 340 -> 326`, `human_vs_ecoli_entrap 0 -> 0`). Smooth $w_p^2$ protein Bayes resolves `0 -> 44` protein groups on `ecoli_vs_human_entrap` (likely trace human keratin/LC carry-over or shared short peptides; reverse `human_vs_ecoli_entrap` stays `0 -> 0`), nudges protein-group eFDP upward in `11` of `21` measurable searches (all within overlapping 95% confidence intervals), moves `null_mbr` Yeast `0.75% -> 0.98%` (`10/1,327 -> 13/1,333`, 95% CI `0.57%–1.66%`, overlapping `0.15.0`) and *E. coli* `0.47% -> 0.70%` (`18 -> 19` entrapment proteins in HeLa), and moves 4-run library `timsTOF` complete protein groups `6,647 -> 6,543` (while complete precursors rise `59,676 -> 59,725`). On `low_input_tims2`, complete precursors rise `6,901 -> 7,227`.
- **Shared-process memory:** Grouped benchmark tasks (`dia_lib_core4`, `dia_own_swath_ecoli_seed5`, `pb_single1_astral1_aif1`, `null_mbr_and_tims4`, `ptm_pxd007058_and_unmod`, `diaphos`, `dda_open_part1/2/3`, `relatives_wrong_species_a/b`) report per-process peak `VmHWM` across that batch job.

## Installation & Quick Start

```bash
pip install cupella
```

```python
import cupella

# Library-free DIA or DDA (acquisition mode auto-detected, including 300-window Astral)
res = cupella.search(["run1.mzML", "run2.mzML"], fasta="proteome.fasta", threads=16)

# Library-based DIA (including Bruker timsTOF .d folders)
res = cupella.search(["run1.d", "run2.d"], library="library.tsv", threads=16)

print(res.psms.head())
print(res.proteins.head())
print(res.protein_matrix.head())
```

See [`METHOD.md`](METHOD.md), [`CLAIM.md`](CLAIM.md), [`C3_CONSTANT_AUDIT.md`](C3_CONSTANT_AUDIT.md), and [`CHANGELOG.md`](CHANGELOG.md) for full algorithmic derivations, provenance, and constant audits.

## License

Licensed under the **Apache-2.0 License**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

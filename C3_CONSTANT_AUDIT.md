# CUPELLA `0.16.0` Constant Audit (`C3`)

- **Version:** `0.16.0`
- **Frozen `HEAD:src`:** `5b8f749c9f2f1f9fbb17cd93b5ba23988779caf0`
- **Frozen `src_sha256`:** `7640b37793124a34ce97b4de121dda244a21fc09487f54e9fb730a128ef4dea1`
- **Source Inventory:** `51` files under `src/` (`19` Python modules, `32` C++20 `_core` headers/sources).
- **Exact Python AST Uppercase Constant Counts (`19` Python files):**
  - Simple `ast.Name` assignment targets: **`94` module-level / `118` all-scope**.
  - Including tuple-unpacked targets (matching `0.15.0` convention): **`112` module-level / `136` all-scope**.

## New & Updated Constants Audited in `0.16.0`

| Constant / Rule | Location | Classification | Empirical `0.5x / 2x` Sensitivity & Justification |
|---|---|---|---|
| `kMaxLen = 128`, `kDim = 64`, `kHeads = 4`, `kLayers = 3` | `src/cupella/_core/spec_attn.hpp:40` | `INFRA/ARCH` | Transformer architecture & dynamic heap `Scratch` cap (never truncates peptides `<= 128` aa; `512 KiB` worker stack safe). |
| `±3.70f` Padé GELU saturation | `src/cupella/_core/spec_attn.hpp:193` | `DERIVED` | Exact minimax rational GELU saturation boundary (`max_abs_err = 1.32e-5`, exact on `±Inf`). |
| `-87.3f` `fast_exp_neg` underflow guard | `src/cupella/_core/spec_attn.hpp:231` | `DERIVED` | Exact IEEE-754 `float32` `exp(-x)` subnormal boundary (`ln(FLT_MIN)`). |
| `epochs = 12`, `top_lr = 2e-3`, `wd = 1e-4`, loss weights `0.3 / 0.5 / 0.5` | `src/cupella/_core/spec_attn.hpp:1246` | `INFRA/OPT` | Self-attention training schedule & multi-task fragment-intensity loss; held-out validation gates acceptance (`>= 400` train / `>= 60` val peptides, `alpha_star > 1e-3`, `blend_loss + 2e-4 < ref_loss`). |
| `kBucketShift = 13` (`1/32 Da` tiles) | `src/cupella/_core/candidate_tiles.hpp:179` | `INFRA/TILE` | Bit-exact fragment m/z indexing bucket width (`memcmp == 0` vs `1/16 Da`, faster DDA lookup). |
| `k = min(n, max(3, (n // 2) + 1))` | `src/cupella/quant.py:468` | `DERIVED` | Zero-constant Rousseeuw–Leroy shortest-half (exact 50% breakdown point; immune to 30% tight spike-in `0.3469 -> 0.0659` log2 vs `0.15.0` `np.median`; breaks down above 50% shifted features at `~2.4–2.5` log2). |
| `nu0 = 2.0` (EB dispersion shrinkage) | `src/cupella/quant.py:573` | `PRIOR_STRENGTH` | Frustrated-cycle error: `0.5x (1.0) -> 0.07424`, `1x (2.0) -> 0.03963`, `2x (4.0) -> 0.01522`; eliminates `n=1` outlier explosion (`0.3709 -> 0.0161`). |
| `n_irls = 12` (Huber IRLS iterations) | `src/cupella/quant.py:583` | `CONVERGENCE_BUDGET` | Frustrated-cycle error: `0.5x (6) -> 0.24161`, `1x (12) -> 0.03963`, `2x (24) -> 0.00803`. |
| `max(1e-3 * max(1.0, sig_pool), ...)` Huber residual floor | `src/cupella/quant.py:604` | `HARMLESS_FLAT` | Numeric guard preventing division by zero on exact-zero residuals (acts as an absolute `1e-3 log2` floor when pooled spread `< 1`, scaling linearly above `1`). |
| `q99 >= 4.0`, `fit_b.gain > fit_a.gain + 1e-3` | `src/cupella/_core/target_law.hpp:70` | `DERIVED` | Smooth strictly out-of-fold $C^1$ upper-99%-quantile log-tail compression (`< 1%` outlier breakdown point) and dual-start Fisher-scoring likelihood selector. |
| `w_p = weight[p] * weight[p]` | `src/cupella/_core/protein_core.hpp:301` | `DERIVED` | Replaces retired `weight >= 0.5` step cliff from `0.15.0` (verified continuous in `tests/test_robustness_and_calibration.py`; lowers 5-seed PG flip rate on 3/3 cohorts). |
| `fit_weights` `[-12.0, 6.0]` | `src/cupella/ptm.py:209` | `DERIVED` | Strictly positive log-parameter box bounds for ungrouped PTM fragment weights (`w = exp(theta) > 0`). |
| `sulfate_share` EM seeds (`0.72 * d_med`, `1.5 * s`, `0.2`) | `src/cupella/ptm.py:209` | `HARMLESS_FLAT` | Multi-start 5-component phosphate/sulfate EM starting-center, width, and mixing initialization seeds; multi-start EM converges to the same MLE mode regardless of starting weights (verified shift-invariant across `-10..+10 ppm` MS1 offsets in `tests/test_robustness_and_calibration.py`). |
| `nu0 = 5.0` EB mobility shrinkage, `nk >= 5` class dispersion | `src/cupella/mobility.py:133` | `PRIOR_STRENGTH` | Replaces retired hard `n < 50` global-MAD cliff from `0.15.0` with continuous empirical-Bayes shrinkage and $C^1$ natural-tangent extrapolation (verified on sparse charge-4 precursors in `tests/test_robustness_and_calibration.py`). |
| `dn.w = sim` in `[0, 1]` (`RunsPrior`) | `src/cupella/_core/runs_core.hpp:123` | `DERIVED` | Zero-constant continuous donor similarity weight replacing unweighted cohort pooling from `0.15.0` (verified continuous at `r = 0` and immune to 8-vs-2 cohort inversion in `tests/test_robustness_and_calibration.py`). |
| `_USUAL = 0.01` (`relatives.py`, updated `0.16.0` note) | `src/cupella/relatives.py:30` | `ACTIVE_MODERATE` | Under stratified `0.16.0`, engages lightly on `orb_human01` (`0.0 -> 0.4%` exchanged, `115` fewer entrapment PSMs) while holding wrong-species absent-peptide PSMs `56%–69%` below `0.14.0` across active runs (`51%–67%` across the `0.001..0.1` sensitivity sweep in `0.15.0`). |
| `_ENOUGH = 50` (tracked open sparse-TMT guard) | `src/cupella/isobaric.py:38` | `OPEN_CLIFF` | Retained from `0.15.0` cumulative ledger (unchanged in `0.16.0`; sparse-TMT data-sufficiency guard). |

---

## Cumulative Prior Audit Ledger (`0.7.0 – 0.15.0`, Preserved Verbatim)

## 1. Literal Inventory & Canonicalization Summary
- **Python uppercase named constants:** 136 all-scope uppercase assignment targets (112 module-level uppercase targets, including tuple-unpacked names, across 19 files in `src/cupella/*.py`)
- **Retired in 0.8.0 (8 of 9 formerly open constants):**
  1. `pre_tol` multiplier (`6.0`, formerly `CLIFF/HEURISTIC`) — replaced by Grenander-PAVA tail boundary `det_linalg::grenander_precursor_tol` (`src/cupella/_core/rt_net.hpp:1128`, bound at `src/cupella/_core/bindings.cpp:2264`, called at `src/cupella/calibration.py:186`, clamped to 4–40 ppm with `<20`-match parametric fallback, `0.5x/2x` flat `<= 0.82%`).
  2. `a4_min_unclaimed = 2` (formerly `CLIFF/HEURISTIC`) — replaced by zero-constant continuous `u*(2-u)` unclaimed-cosine weighting (`src/cupella/_core/dia_core.hpp`).
  3. All 6 formerly open DIA seed-path constants (`rt_w_rank = 1.5`, `rt_clip = 12.0`, `n_anch_thr = 40`, `n_pos_thr = 30`, `n_min_pos = 15`, `n_min_neg = 50`) — retired via Sanov-KL / variance-matched Multi-Knockoff+ seeding (`src/cupella/engine.py:2237`) and empirical-Bayes DIA calibration.
- **Retired in 0.12.0 (final 1 of the 9 original constant cliffs -> `0 / 9` original DIA/DDA cliffs remaining):**
  4. `ms2_tol` Student-t `df = 4` (`src/cupella/engine.py`) — flattened from `-8.12% / -7.37%` (measured in `0.5.0`) down to `-1.52% / -1.42%` (`20,517 / 20,834 / 20,539` precursors) on archived `0.12.0` SWATH library DIA (and `-1.18% / -0.57%` on pre-final `v0.12.0-dev` SWATH library-free) by unified 64-step non-parametric evidence tables (`evidence_core.hpp`).
- **Original DIA/DDA constant cliffs remaining: 0 / 9.** One separately tracked sparse-TMT data-sufficiency guard (`_ENOUGH = 50` in `src/cupella/isobaric.py`, 0 change on full runs at `25/100`) remains documented below.

### Open Constant Cliffs (0 of 9 Original DIA/DDA Cliffs; 1 Sparse-TMT Data-Sufficiency Guard)

| # | Name | Location | Value | Class | Sensitivity / Notes |
|---:|---|---|---:|---|---|
| — | *All 9 original DIA/DDA constant cliffs retired* | — | — | `HARMLESS_FLAT` / `DERIVED` | Final open cliff `ms2_tol` Student-t `df = 4` retired in `0.12.0` (`<= 1.52%` across `df = 2, 4, 8`). |
| 1 | `_ENOUGH` (TMT co-isolation fit spectrum sufficiency gate) | `src/cupella/isobaric.py:38` | 50 | `DATA_SUFFICIENCY_GUARD` (Open) | 0 change at `25/100` on full TMT runs; switches between 49 and 50 spectra on ultra-sparse runs (returns missing errors rather than false positives). |

### Audited 0.8.x–0.10.0 Algorithmic Constants (`HARMLESS_FLAT`, `DERIVED`, `DATA_SUFFICIENCY_GUARD`, `INFRA/GUARD`, & `UNSWEPT`)

| Name | Location | Value | Class | `0.5x / 2x` Sweep / Justification |
|---|---|---:|---|---|
| `rt_slope` (fallback RT scale) | `src/cupella/engine.py:3551`, `src/cupella/runs.py:254` | 1.0277 | `HARMLESS_FLAT` | `-0.3%` on *E. coli* LIB across `0.5x / 2x`. |
| Decoy-only competition cut (`med + 1.5 * MAD`) | `src/cupella/engine.py:385` | 1.5 (guard `n >= 50`) | `HARMLESS_FLAT` | `0.0%` diff on *E. coli* LIB at `0.75` and `3.0`; decoy-only prevents enriched-window disablement. |
| Lowered tree-model gates (`outer`, `inner`, `new`) | `src/cupella/engine.py:2460`, `:2578` | 50 / 30 (retired legacy 40/100, 20/50, 40 in 0.12.0) | `HARMLESS_FLAT` | `0.0%` diff on *E. coli* LIB vs. legacy 200/500, 100/250, 200; enables sparse-run rescoring. |
| Exact-mass positional-isomer m/z bin | `src/cupella/engine.py:338` | 0.01 Th (`rint(pmz*100)`) | `DERIVED` | Absorbs float32 library rounding while staying 25x–400x below Deamidation / `Ox@M` / `Phospho` mass shifts; exact sequence preserves `I`/`L` ortholog competition. |
| Per-mod subgroup MK+ floor (`m=3`, `q<=0.01`) | `src/cupella/fdr.py:14` | `T >= 34` | `DERIVED` | Exact arithmetic of Barber-Candès `(1+D)/(3*T) <= 0.01`. |
| DDA unmix & spectrum-model constants (4) | `src/cupella/_core/unmix.hpp:1`, `src/cupella/_core/spectrum_model.hpp:56` | `0.7`, etc. | `HARMLESS_FLAT` | All 4 swept `0.5x / 2x` -> `<= 1.03%`. |
| `det_grenander_precursor_tol` clamp & fallback | `src/cupella/calibration.py:186` | `4–40 ppm`, `n < 20` | `INFRA/GUARD` | Safety clamp and low-count parametric fallback around Grenander-PAVA tail boundary. |
| Site-model starting curves (`_START`, 6 values) | `src/cupella/ptm.py:31` | `(-1.0, 0.6, 0.8, 0.7, 1.15, 0.28)` | `HARMLESS_FLAT` | `0.5x / 2x` across all 6 pools: `916–943` 1% FLR sites (`3.47%–4.03%` true wrong). |
| Site-model prior pseudo-count (`_START_FRAGMENTS`) | `src/cupella/ptm.py:32` | `20.0` | `HARMLESS_FLAT` | `10 / 20 / 40` gives identical DIAphos sites (`0.00%` diff). |
| Site-model weight prior (`fit_weights` mean / sd) | `src/cupella/ptm.py:92` | `0.5 / 1.0` | `HARMLESS_FLAT` | `0.5x / 2x` flat across all 6 pools (`916–943` 1% FLR sites). |
| Site-model training posterior cut (`right > 0.5`) | `src/cupella/ptm.py:345` | `0.5` | `DERIVED` | Exact Bayes MAP boundary (more likely right than wrong). |
| Site-model agreement EM (`join_peaks`) | `src/cupella/ptm.py:237` | `1e-6..1-1e-6`, `tol=1e-9` | `DERIVED` | Exact zero-constant Bayes factor `B_ij = K * sum_k p_i(k) p_j(k)` with numerical convergence guards. |
| Site-model sulfate gate (`n < 20`) | `src/cupella/ptm.py:153` | `20` matches | `DATA_SUFFICIENCY_GUARD` | Below 20 confident phospho matches, sulfate correction abstains cleanly (0 sulfate detected). |
| Site-model peak-density window (`kHalfWindow`) | `src/cupella/_core/site_model.hpp:32` | `50.0 m/z` | `HARMLESS_FLAT` | `25 / 100` gives `2.13% / 2.06%` wrong and `4,653 / 4,650` sites (base `2.02%`, `4,650`). |
| Site-model intensity spread pseudo-peaks (`spread_`) | `src/cupella/_core/site_model.hpp:189` | `5.0` | `HARMLESS_FLAT` | `2.5 / 10` gives `2.02% / 2.02%` wrong and `4,650 / 4,651` sites (base `2.02%`, `4,650`). |
| Site-model training caps (`_TRAINING_MATCHES`, `_MOST_PLACEMENTS`) | `src/cupella/ptm.py:27`, `:29` | `2000 / 512 / 2048` | `INFRA/GUARD` | Memory/runtime bounds on combinatorial phospho isomer enumeration (`ptm.py:27-29`). |
| Library-free direct fragment-tol multipliers | `src/cupella/own_library.py:71`, `:73` | `4.5` (ppm), `3.5` (Da) | `UNSWEPT` | Inherited sigma multipliers for direct-search calibration (`[10, 45]` ppm / `[0.30, 0.65]` Da); unswept. |
| `kDisplacement` / `other_windows` (displaced decoy shifts) | `src/cupella/_core/chemistry.hpp:136`, `src/cupella/own_library.py` | `5, -5, -6` teeth of `1.0005 Da` | `HARMLESS_FLAT` | Comb is averagine spacing; `3, -3, -4` and `10, -10, -11` teeth give *E. coli* precursors `11,905 -> 12,000` and `12,034`, false `Ox@M` in simulated runs unchanged. |
| Second-look fold sufficiency gate | `src/cupella/own_library.py:207` | `100` targets & `100` decoys per fold | `DATA_SUFFICIENCY_GUARD` | `50` and `200`: same calls in simulated runs. |
| `_LOOK_ROWS` (second-look row cap) | `src/cupella/own_library.py:30` | `600,000` | `INFRA/GUARD` | Memory cap on modified matches entering the second look. |
| Per-kind 5% training error guard | `src/cupella/engine.py:2857` | `0.05` (`q <= 0.01` global, `<= 0.05` per kind) | `UNSWEPT` | Data-sufficiency / calibration guard preventing any modified kind above 5% error from entering library-free model training; unswept in 0.10.0. |
| Median-decoy admission bar | `src/cupella/engine.py:2878` | `median(decoy scores)` | `UNSWEPT` | Keeps library-free candidate forms at or above the run's median decoy score; unswept in 0.10.0. |
| `SpecConvModel` min train/val peptides | `src/cupella/_core/spec_net.hpp:567` | `200 / 40` | `UNSWEPT` | Minimum training/validation peptides to fit C++20 intensity network. |
| `RtConvModel` min train/val peptides | `src/cupella/_core/rt_net.hpp:588` | `256 / 32` | `UNSWEPT` | Minimum training/validation peptides to fit C++20 RT network. |
| `DigestPartitions` & `score_dia_window_indexed` | `src/cupella/_core/chemistry.hpp:433`, `src/cupella/_core/dia_core.hpp:2791` | `0` algorithmic constants | `INFRA/TILE` | Bit-exact sharded digest and per-window DIA extraction (0 output change). |

### Isobaric Labels (`isobaric.py`): Every Constant Halved and Doubled over Ten Recordings

Largest change of the median log2 change (true 0.90; three runs of PXD040449) and largest change of a knock-out ratio (five runs of PXD008009 and PXD029458) at the lower / the upper value. Three random starts of the fit give the same shares within 0.001.

| Constant | Value | Class | Lower / upper value: median log2, knock-out ratio |
|---|---:|---|---|
| Reach of the isolation window beyond the stated width | 0.6 Th | `HARMLESS_FLAT` | 0.004, 0.008 / 0.009, 0.010 |
| Step of the window shape | 0.1 Th | `HARMLESS_FLAT` | 0.004, 0.002 / 0.010, 0.011 |
| Weight of the stated window | 0.03 | `HARMLESS_FLAT` | 0.002, 0.005 / 0.024, 0.008 |
| Expected spread of the factors by kind of peptide (log) | 1.0 | `HARMLESS_FLAT` | 0.052, 0.038 / 0.017, 0.018 |
| Expected spread of the exponent (log) | 0.5 | `HARMLESS_FLAT` | 0.002, 0.006 / 0.000, 0.002 |
| Expected spread of the hidden part (log) | 1.0 | `HARMLESS_FLAT` | 0.003, 0.001 / 0.001, 0.001 |
| Bins of the noise of complement ions | 20 | `INFRA/TILE` | 0.001, 0.002 / 0.000, 0.001 |
| Bins of the noise of spectra by total, by share | 10, 5 | `INFRA/TILE` | 0.003, 0.002 / 0.002, 0.001; 0.001, 0.001 / 0.001, 0.001 |
| Tolerance of the fit | 0.01 | `INFRA/TILE` | 0.001, 0.000 / 0.002, 0.000 |
| Bound of the log odds | 7 | `INFRA/GUARD` | 0.001, 0.001 / 0.000, 0.000 |
| Variance scales of precursors | 2^0 to 2^10 | `HARMLESS_FLAT` | 0.001, 0.000 / 0.003, 0.002 (steps of 4) |
| Light isotopes left at labelled positions | 0.0076 | `DERIVED` (five certificates) | 0.007, 0.007 / 0.003, 0.014 |
| Steadying of the scale, length of late steps | 1, 5 / round | `INFRA/GUARD` | 0.000, 0.000 / 0.000, 0.000; 0.002, 0.001 / 0.000, 0.000 |
| Spectra needed for a calibration (`_ENOUGH`, `src/cupella/isobaric.py:38`, fallback `:397`) | 50 | `DATA_SUFFICIENCY_GUARD` | Below 50 spectra with a sibling precursor returns plain sums (`-0.7` to `-1.2` vs. `-1.7` to `-2.5` log2 just above the line on simulated `-2.0` change); `0.000` across `25/100` on the 10 full recordings. |
| Value of an absent protein, in standard errors | 1 / 2 | `DERIVED` (arcsinh) | 0.026, 0.006 / 0.062, 0.014 |

---

## Historical 0.7.0 53-Constant Audit Table (Retained for Continuity; Module Paths, 8 Retired in 0.8.0 as Noted Above)

## 2. Master Classification Table (53 Swept Constants; 9 Open)

Reference 1x baselines — `[0.3.1]`: DDA 2 fmol 8,644/38 PSMs, *E. coli* 6-frag 9,861/44 pf precs, Mouse Cortex 69,785/120 pf precs, HeLa 0.5h 33,212/27 pf precs, SWATH Kidney 14,259/21 pf precs; `[0.3.2]`: *E. coli* 6-frag 9,828/45 pf precs, Mouse Cortex 69,880/133 pf precs, SWATH Kidney 14,052/26 pf precs; `[0.4.0]`: *E. coli* 6-frag 9,882/46 pf precs, Mouse Cortex 70,131/109 pf precs, SWATH Kidney 14,846/32 pf precs; `[0.5.0]`: *E. coli* 6-frag 10,019/46 pf precs, Mouse Cortex 70,537/120 pf precs, SWATH Kidney 14,979/25 pf precs.

| Constant / Rule | Location | Value | Perturbation sweep (`0.5x / 1x / 2x` or ablation) | Class | Status / Note |
|---|---|---|---|---|---|
| `pre_tol` mult | `src/cupella/calibration.py` | clip(6*sig, 4, 40) | `[0.2.0]` 3.5*sig loses -1,480 PSMs; 8*sig spikes sulfation 12->23 | `CLIFF/HEURISTIC` | **OPEN (1/9)** — Student-t min-tau regressed open DDA |
| `rt_w_rank` | `src/cupella/engine.py` | 1.5 | `[0.5.0]` e6: 0.75 10,006 (-0.13%), 3.0 10,053 (+0.34%); SWATH: 0.75 14,786 (-1.29%), 3.0 15,113 (+0.89%) | `HARMLESS_FLAT` | **OPEN (4/9)** — shared by MAD-scaled coel |
| `rt_clip` | `src/cupella/engine.py` | 12.0 | `[0.3.0]` *E. coli* 6f: 6 9,703 · 12 9,713 · 24 9,713 (±0.10%) | `HARMLESS_FLAT` | **OPEN (5/9)** — seed-path target |
| `n_anch_thr` | `src/cupella/engine.py` | 40 | `[0.3.1]` HeLa 0.5h: 20 33,212 · 40 33,212 · 80 32,942 (-0.81%) | `HARMLESS_FLAT` | **OPEN (6/9)** — flattened from +7.2% |
| `n_pos_thr` | `src/cupella/engine.py` | 30 | `[0.3.1]` HeLa 0.5h: 15 33,212 · 30 33,212 · 60 32,948 (-0.79%) | `HARMLESS_FLAT` | **OPEN (7/9)** — flattened from -4.6% |
| `n_min_pos` | `src/cupella/engine.py` | 15 | `[0.3.0]` HeLa 0.5h & 1h: 8 / 15 / 30 all 0.00% | `INFRA/TILE` | **OPEN (8/9)** — Pass-1 abstention floor |
| `n_min_neg` | `src/cupella/engine.py` | 50 | `[0.3.0]` HeLa 0.5h & 1h: 25 / 50 / 100 all 0.00% | `INFRA/TILE` | **OPEN (9/9)** — Pass-1 abstention floor |
| `inner_lr` | `src/cupella/engine.py` | 0.20 | `[0.3.2]` e6: 0.10 9,760 (-0.69%), 0.40 9,858 (+0.31%); Mouse: 0.10 69,270 (-0.87%), 0.40 70,070 (+0.27%) | `HARMLESS_FLAT` | Iso-budget with `inner_div=4` (`lr*n=30`) |
| `inner_div` | `src/cupella/engine.py` | 4 (`600//4=150`) | `[0.7.0]` e6: 100 trees 9,969 (-0.35%), 150 10,004, 300 10,031 (+0.27%) | `HARMLESS_FLAT` | Fixed inner OOF budget (`600 // 4 = 150`); outer early-stop runs after OOF |
| `rel_tol` | `src/cupella/engine.py` | 0.005 | `[0.3.1]` e6: 0.0025 +0.00%, 0.01 +0.21%; Mouse: 0.0025 +0.00%, 0.01 -0.13% | `HARMLESS_FLAT` | Inner-OOF self-stopping relative gain |
| `qtail_pct` | `src/cupella/engine.py` | 99.5 | `[0.3.1]` e6: 99.0 +0.00%, 99.9 +0.01%; Mouse: 99.0 -0.50%, 99.9 -0.02% | `HARMLESS_FLAT` | Anchor-tail OOF RT residual quantile |
| `oof_max` | `src/cupella/engine.py` | 4 rounds (`range(1,5)`) | `[0.3.1]` e6: 2 -0.46%, 7 -0.24%; Mouse: 2 -0.65%, 7 +0.05% | `HARMLESS_FLAT` | **Binding 4-round budget** (59/60 folds hit 4 in 0.6.0; `range(1,8)` runs 4–6) |
| `rt_tail_min_n` | `src/cupella/engine.py` | 200 | `[0.3.1]` SWATH: 100 14,259 (+0.00%), 400 14,051 (-1.46%); HeLa 0.5h: 100/400 33,212 (0.00%) | `HARMLESS_FLAT` | Min anchors for `tail_half_min` (also lines 1581, 1584) |
| `inner_min_pos` | `src/cupella/engine.py` | 100 | `[0.3.1]` e6: 50/200 9,861 (0.00%); SWATH: 200 14,259 (0.00%) | `INFRA/TILE` | Min inner-fold training positives |
| `inner_min_neg` | `src/cupella/engine.py` | 250 | `[0.3.1]` e6: 125/500 9,861 (0.00%) | `INFRA/TILE` | Min inner-fold training negatives |
| `inner_min_pos_new` | `src/cupella/engine.py` | 200 | `[0.3.1]` e6: 100/400 9,861 (0.00%); SWATH: 400 14,259 (0.00%) | `INFRA/TILE` | Min inner-OOF 1% positives to advance |
| `inner_iter_floor` | `src/cupella/engine.py` | removed (150) | `[0.7.0]` Floor `100` removed in 0.7.0; fixed `600 // 4 = 150` (100 trees -0.35% on e6) | `HARMLESS_FLAT` | Eliminated in 0.7.0 (`_in_iters = 600 // 4`) |
| `w_thr` Occam | `src/cupella/fdr.py` | 0.50 | `[0.3.0-r5]` HeLa 2h: 0.25 6,336 · 0.50 6,318 · 0.75 6,268 | `DERIVED` | Exact Bayes 0–1 MAP boundary |
| `m` decoys | `src/cupella/engine.py` | 3 | Exact Multi-Knockoff+ `1/(1+m)` | `DERIVED` | Structural resolution |
| `K` CV folds | `src/cupella/fdr.py` | 3 / 5 | 3-fold rescoring; 5-fold PG-disjoint OOF PAVA | `INFRA/TILE` | Deterministic SplitMix64 partition |
| `IRLS max_iter` | `src/cupella/engine.py` | 50 | Early-stops at Newton tolerance | `INFRA/TILE` | Eliminates IRLS `converged=false` |
| `HGB z_thr` | `src/cupella/_core/hgb_core.hpp` | 2.0 | `[0.3.0-r7]` *E. coli* 6f: 1.0 9,708 · 2.0 9,664 · 4.0 9,683 | `HARMLESS_FLAT` | Paired balanced-deviance SE stop |
| `HGB cap` | `src/cupella/engine.py` | 600 | `[0.3.0-r7]` HeLa 0.5h 6f: 300 28,581 · 600 28,694 · 1,200 28,775 (0.4%) | `HARMLESS_FLAT` | **Binding runtime ceiling** (`hgb_cap_hit`) |
| `lib_ridge lam` | `src/cupella/_core/lib_core.hpp` | max(10.0, 1e-4*n) | Prevents singular 124-param probit Ridge | `INFRA/TILE` | Scales linearly with `n` |
| `lib_prior` | `src/cupella/_core/lib_core.hpp` | 20.0 | `[0.3.0-r5]` *E. coli* 12f: 10 9,826 · 20 9,823 · 40 9,785 (±0.39%) | `HARMLESS_FLAT` | Decoy Dirichlet pseudo-count |
| `decoy att` | `src/cupella/_core/lib_core.hpp` | 24 / 28 / 40 / 56 | `[0.3.0-r5]` *E. coli* 12f: 12 9,755 · 24 9,823 · 48 9,690 (±1.35%) | `HARMLESS_FLAT` | Collision-free retry ladder |
| `DDA K0` | `src/cupella/_core/dda_core.hpp` | 48 | `[0.3.0]` Cond. A: 24 63,711 · 48 63,717 · 96 63,715 (±0.009%) | `INFRA/TILE` | Initial exact heap warm-up |
| `DDA ub_w` | `src/cupella/_core/dda_core.hpp` | 0.45 / 0.70 / 0.85 | `[0.3.0]` Cond. A: 0.5x 63,629 · 1x 63,717 · 1.5x 63,754 (±0.14%) | `HARMLESS_FLAT` | Upper-bound weights for `spec_z` |
| `MBR alpha_cand` | `src/cupella/engine.py` | 0.15 | `[0.3.0]` 1/25 Gamma: 0.075 2,391 · 0.15 2,390 · 0.30 2,386 | `HARMLESS_FLAT` | T/D-symmetric MBR candidate cutoff |
| `MBR hw_floor` | `src/cupella/engine.py` | 0.35 min | `[0.3.0]` 1/25 Gamma: 0.175 2,382 · 0.35 2,390 · 0.70 2,389 | `HARMLESS_FLAT` | Minimum RT transfer half-window |
| `MBR HGB l2` | `src/cupella/engine.py` | 20.0 | `[0.3.0]` 1/25 Gamma: 10 2,389 · 20 2,390 · 40 2,389 | `HARMLESS_FLAT` | MBR HGB L2 leaf regularization |
| `MBR HGB iter` | `src/cupella/engine.py` | 250 | `[0.3.0]` 1/25 Gamma: 125 2,382 · 250 2,390 · 500 2,390 | `HARMLESS_FLAT` | MBR HGB tree count |
| `MBR anchors` | `src/cupella/engine.py` | 40 / 20 | `[0.3.0]` 1/25 Gamma: 0.5x/1x/2x all 2,390 (0.00%) | `INFRA/TILE` | Minimum alignment anchors |
| `MBR cand_gates` | `src/cupella/engine.py` | 100 / 30 / 50 | `[0.3.0]` 1/25 Gamma: 0.5x/1x/2x all 2,390 (0.00%) | `INFRA/TILE` | Minimum MBR training counts |
| `MBR max_depth` | `src/cupella/engine.py` | 5 | `[0.3.0]` 1/25 Gamma: 3 2,385 · 5 2,390 · 10 2,390 (±0.21%) | `HARMLESS_FLAT` | MBR HGB tree depth |
| `quant delta` | `src/cupella/quant.py` | 0.01 | `[0.3.0]` HYE4 & Gamma: ±0.003 medians/IQRs | `HARMLESS_FLAT` | Relative SNR noise-sliver scale |
| `quant c_neg` | `src/cupella/quant.py` | 0.50 | `[0.3.0]` HYE4 E IQR: 0.25 0.624 · 0.50 0.601 · 1.00 0.602 | `HARMLESS_FLAT` | Asymmetric Cauchy lower-tail weight |
| `quant cap_mult` | `src/cupella/quant.py` | 4.0 | `[0.3.0]` HYE4 E IQR: 2.0 0.612 · 4.0 0.601 · 8.0 0.608 | `HARMLESS_FLAT` | Hyperbolic run-sum saturation cap |
| `quant gamma_miss` | `src/cupella/quant.py` | 0.25 | `[0.3.0]` HYE4 E med -1.916/-1.981/-2.044 | `HARMLESS_FLAT` | Missing-fragment EB prior weight |
| `DDA comb_xcorr_w` | `src/cupella/engine.py` | 1.0 | `[0.2.0]` 0.5x 8,612 · 2.0x 8,660 | `HARMLESS_FLAT` | Composite initial ranking weight |
| `output_max_q` | `src/cupella/engine.py` | max(fdr, 0.05) | Default TSV export filter (OR-filter in DIA, PR #9) | `INFRA/TILE` | Output-only; in-memory untouched |
| `rdev_exc2_thr` | `src/cupella/_core/dia_core.hpp` | 0.6931 (`ln 2`) | `[0.4.0]` e6: 0.347 9,948 (+0.67%), 1.386 9,904 (+0.22%); Mouse: 0.347 70,192 (+0.09%), 1.386 70,250 (+0.17%) | `HARMLESS_FLAT` | 2x fragment-excess threshold |
| `rdev_clip` | `src/cupella/_core/dia_core.hpp` | 10.0 | `[0.4.0]` e6: 5 9,919 (+0.37%), 20 9,874 (-0.08%); Mouse: 5 70,168 (+0.05%), 20 70,197 (+0.09%) | `HARMLESS_FLAT` | Log-ratio excess/deficit/skew clamp |
| `sa_gap_clip` | `src/cupella/_core/dia_core.hpp` | 20.0 | `[0.4.0]` e6: 10 9,850 (-0.32%), 40 9,969 (+0.88%); Mouse: 10 70,301 (+0.24%), 40 70,225 (+0.13%) | `HARMLESS_FLAT` | Same-apex score-gap clamp |
| `tail_cap_mult` | `src/cupella/engine.py` | 16.0 | `[0.4.0]` e6: 8/32 9,882 (0.00%); Mouse: 8 70,220 (+0.13%), 32 70,131 (0.00%); SWATH: 8 15,042 (+1.32%), 32 14,846 (0.00%) | `HARMLESS_FLAT` | Caps 1% gross RT outliers (also lines 1581, 1584) |
| `ms2_tol t4 df` | `src/cupella/engine.py:3182` | 4 (`p0=3/8`) | `[0.5.0]` e6: df=2 9,881 (-1.38%), df=4 10,019, df=8 9,722 (-2.96%), noclip 10,019 (0.00%); SWATH: df=2 13,762 (-8.12%), df=4 14,979, df=8 13,875 (-7.37%), noclip 14,979 (0.00%) | `CLIFF/HEURISTIC` | **OPEN (2/9)** — `df=2/8` exceeds 2%; outer clip non-binding |
| `tmt_tol_da_cap` | `src/cupella/_core/bindings.cpp:1696` | 0.0025 Da | Physical half-gap of 6.32 mDa TMT10/TMTpro N/C doublet (`< 3.16 mDa`) | `DERIVED` | Exact isotopologue separation bound |
| `a4_min_unclaimed` | `src/cupella/engine.py` | 2 | `[0.6.0]` e6: 1 -> 10,106 (+0.77%), 2 -> 10,029, 3 -> 9,707 (-3.21%); SWATH: 1 -> 15,126 (+0.15%), 3 -> 15,092 (-0.07%) | `CLIFF/HEURISTIC` | **OPEN (3/9)** — newly swept in 0.6.0 (`minu=3` exceeds 2% on e6) |
| `a4_sc_cut_mad` | `src/cupella/engine.py` | 1.5 | `[0.6.0]` e6: 0.75 -> 10,029 (+0.00%), 3.0 -> 10,029 (+0.00%) | `HARMLESS_FLAT` | Closed (`0.00%` across 4x range) |
| `hgb_l2_reg` | `src/cupella/engine.py` | 10.0 | `[0.6.0]` e6: 5 -> 10,015 (-0.14%), 20 -> 9,991 (-0.38%); SWATH: 5 -> 14,997 (-0.70%), 20 -> 15,129 (+0.17%) | `HARMLESS_FLAT` | Closed (<= 0.70% across 4x range) |
| `hgb_min_leaf` | `src/cupella/engine.py` | 40 | `[0.6.0]` e6: 20 -> 10,002 (-0.27%), 80 -> 10,016 (-0.13%) | `HARMLESS_FLAT` | Closed (<= 0.27% across 4x range) |

### Constants of the Protein Prior (`src/cupella/_core/prior_core.hpp`, `src/cupella/prior.py`)

Each algorithmic constant was halved and doubled on seven searches (three DDA runs and four spectral-library DIA runs, 10,913 to 173,090 calls at 1%); every call count moved by at most 0.17%.

| Name | Value | Class | Largest change / role |
|---|---:|---|---|
| Grid of rates: steps per unit of log odds | 2 | `HARMLESS_FLAT` | -0.11% (HeLa DIA, value 1.0) |
| Law of the rates: stop when less than this share of proteins moves | 0.001 | `HARMLESS_FLAT` | -0.17% (SWATH, value 0.002) |
| Messages of shared peptides: stop when less than this share changes | 0.001 | `HARMLESS_FLAT` | -0.09% (TripleTOF DDA 1, value 0.002) |
| Damping of the messages | 0.5 | `HARMLESS_FLAT` | -0.12% (TripleTOF DDA 1, value 1.0) |
| Prior in the likelihood ratio: steps per unit of log odds | 8 | `HARMLESS_FLAT` | +0.03% (TripleTOF DDA 2, value 4.0) |
| Decoys added to every block of the ratio | 0.5 | `HARMLESS_FLAT` | -0.08% (*E. coli* DIA, value 0.25) |
| True matches a block needs to count | 0.5 | `HARMLESS_FLAT` | -0.01% (human Orbitrap DDA, value 0.25) |
| Rows of a starting PAVA block / max block divisor | 16 / 65536 | `INFRA/TILE` | -0.04% (TripleTOF DDA 1, value 32); caps PAVA block count |
| Coarse grid step & Newton cap/tol in `ScoreRatio::best` | 2.0 / 200 / 1e-12 | `INFRA/GUARD` | Global bracket + convergence guard for bimodal blocks |
| PAVA merge tie tolerance / minimum knot count & span | 1e-9 / 2 / 1e-6 | `INFRA/GUARD` | Numeric tie-merge and non-degenerate chord guard |
| Log-ratio / log-odds clamp & underflow floor | 40.0 / 1e-300 / 1e-15 | `INFRA/GUARD` | 0.00%; prevents IEEE-754 exp/log overflow and bounds bin count `B <= 641` |
| Minimum expected true peptides gate & component CV folds | 1.0 / 3 | `INFRA/GUARD` | Activates prior only when `>= 1` expected true peptide; 3-fold component-disjoint CV |
| Iteration limits: law 1,000; messages 100; diagnostic rate print floor | 1000 / 100 / 1e-3 | `INFRA/GUARD` | 0.00%; convergence ceiling and JSON display filter |

### Additional Constants Audited Since `v0.10.0` (`isobaric.py`, `engine.py`)

| Name | Location | Value | Class | Evidence / status |
|---|---|---:|---|---|
| `_ENOUGH` (TMT co-isolation fit spectrum sufficiency gate) | `src/cupella/isobaric.py` | 50 | `CLIFF/HEURISTIC` (Open) | Disclosed data-sufficiency cliff: 0 change at 25/100 on 4 real runs; switches between 49 and 50 spectra on sparse runs (returns missing errors rather than false positives). Sole remaining sparse-TMT data-sufficiency guard after retiring all 9 original DIA/DDA constant cliffs (`ms2_tol t4 df = 4` retired in `0.12.0`). |
| `_LIGHT_N`, `_HEAVY_PER_DA`, `_UNSEEN`, `_DEFAULT_HALF_WIDTH` | `src/cupella/isobaric.py` | 200 / 2e-4 / 0.1 / 0.35 | `HARMLESS_FLAT` / `INFRA/GUARD` | 0.5x/2x sensitivity sweep: `<= 0.010` log2 median shift on real recordings (`<= 0.016` on knock-out ratios); `_UNSEEN` affects only spectra lacking both MS1 survey and complement ions. |
| `_run_dia_symmetric_mbr` fold scaling | `src/cupella/engine.py` | `log(pos/neg)` (retired `1e-3` MAD floor) | `DERIVED` | Replaced `max(1e-3, MAD)` fold scaling with exact sample-prior-free log-Bayes-factor (`rv - log(pos/neg)`), eliminating 100x small-run fold stretch. |

### Constants of the Training of the Two Networks (`src/cupella/_core/one_cycle.hpp`, `rt_net.hpp`, `spec_net.hpp`)

Each was halved and doubled on four data-dependent runs (12,868 to 46,230 matches at 1%).

| Name | Value | Class | Largest change of the matches at 1% | Largest change of the protein groups at 1% |
|---|---:|---|---|---|
| One cycle: share of the steps in which the step size rises | 0.15 | `HARMLESS_FLAT` | +0.74% (TripleTOF 2, 0.075) | -2.03% (TripleTOF 1, 0.075) |
| One cycle: first step over the largest | 0.1 | `HARMLESS_FLAT` | +0.27% (TripleTOF 2, 0.2) | -0.89% (*E. coli* Orbitrap, 0.05) |
| Retention network: channels | 32 | `HARMLESS_FLAT` | -0.48% (TripleTOF 1, 16) | -1.77% (TripleTOF 1, 16) |
| Retention network: peptides of a batch | 128 | `HARMLESS_FLAT` | +0.80% (TripleTOF 2, 256) | -1.26% (TripleTOF 1, 256) |
| Retention network: largest step size | 0.008 | `HARMLESS_FLAT` | +0.54% (TripleTOF 2, 0.004) | -2.09% (TripleTOF 1, 0.016) |
| Retention network: passes over the data | 16 | `HARMLESS_FLAT` | +0.64% (TripleTOF 2, 32) | -2.13% (TripleTOF 1, 8) |
| Spectrum network: channels | 48 | `HARMLESS_FLAT` | +0.54% (TripleTOF 2, 24) | -0.74% (TripleTOF 1, 24) |
| Spectrum network: spectra of a batch | 64 | `HARMLESS_FLAT` | +0.28% (TripleTOF 2, 32) | -0.84% (TripleTOF 1, 128) |
| Spectrum network: largest step size | 0.0064 | `HARMLESS_FLAT` | +0.58% (TripleTOF 2, 0.0128) | -0.71% (TripleTOF 1, 0.0032) |
| Spectrum network: passes over the data | 8 | `HARMLESS_FLAT` | +0.46% (TripleTOF 2, 16) | -0.55% (TripleTOF 1, 4) |
| Trees below the spectrum network | 100 | `HARMLESS_FLAT` | +0.70% (TripleTOF 2, 50) | -0.71% (TripleTOF 1, 200) |

### Constants of 4D Bruker timsTOF Reading, Ion Mobility, and Protein-Prior Fold Guards (`tims.py`, `mobility.py`, `tims_reader.hpp`, `prior.py`)

| Name / Expression | File | Value | Class | Audit Justification |
|---|---|---:|---|---|
| `_FEW`, `_FOLDS`, `_REACH`, `_FAR`, `_SLICE` | `src/cupella/mobility.py` | 50 / 3 / 3.0 / 10.0 / 3.0 | `INFRA/GUARD` / `HARMLESS_FLAT` | Minimum 50 confident anchors for 3-fold OOF mobility regression; `3.0`-SD window/slice width and `10.0`-SD far clamp match Gaussian/Cauchy peak support. |
| `climb = 2.0`, `kPieces = 1024` | `src/cupella/_core/tims_reader.hpp` | 2.0 / 1024 | `INFRA/TILE` | `2*sigma` centroid mode-climbing reach and 1,024-piece streaming batch size. |
| Giant-component fallback & fold guards (`0.85`, `32`, `16`) | `src/cupella/prior.py` | 0.85 / 32 / 16 | `INFRA/GUARD` | Round-robin fallback when one connected component exceeds 85% of peptides; minimum 32 peptides for `MatchOdds` and 16 training rows per fold. |

### Unified Single-Judge DIA Rescoring (`src/cupella/evidence.py`, `src/cupella/_core/evidence_core.hpp`, `src/cupella/engine.py`) & Retirement of `ms2_tol` Student-t `df = 4` (`0 / 9` Open Cliffs!)

Because every DIA feature column (including fragment mass-error features) now enters through a non-parametric 64-step empirical-Bayes random-walk table plus depth-4 column-subsampled trees, far-tail chance peaks admitted at wider `ms2_tol` saturate cleanly in the outer bins instead of tilting a global linear weight. Across `df in {2, 4, 8}`, archived final `0.12.0` **SWATH library DIA** moves by at most `-1.52% / -1.42%` (`20,517 / 20,834 / 20,539` precursors, down from `-8.12% / -7.37%` in `0.5.0`), and a pre-final `v0.12.0-dev` **SWATH library-free DIA** check moved by `-1.18% / -0.57%` (`25,269 / 25,571 / 25,425` vs. final `25,462`), retiring the last of the 9 original constant cliffs (`0 / 9` original DIA/DDA cliffs remaining). Row-order `kSample = 65536` and `kFew = 8` warm-start strides were eliminated completely. Solver/tiling infra literals in `evidence_core.hpp` (`kTile = 32`, `kBlocks = 64`, `kTogether = 16`, `rough` clamp `[1e-9, 100.0]`, `1e-5` curvature skip, `0.25` Hessian refresh, `1e-9`/`1e-12` Cholesky floors, `1e-3` line-search floor, `1e-4` Armijo) are strictly numerical/SIMD `INFRA/TILE` constants.

| Name / Expression | File | Value | Class | Audit Justification |
|---|---|---:|---|---|
| `ms2_tol` Student-t `df = 4` | `src/cupella/engine.py` | 4.0 | `HARMLESS_FLAT` (Retired!) | Final `0.12.0` SWATH lib (`df=2/4/8`: `-1.52%` / `0` / `-1.42%`; `0.5.0` was `-8.12%/-7.37%`) and pre-final `v0.12.0-dev` SWATH lib-free (`-1.18%` / `0` / `-0.57%`): flat `<= 1.52%`. |
| `_TREES`, `_STEP`, `_DEPTH`, `_SHARE`, `_LEAF`, `_SHRINK` | `src/cupella/evidence.py` | 100 / 0.3 / 4 / 0.2 / 40 / 10.0 | `HARMLESS_FLAT` | 0.5x/2x sweep across SWATH, *E. coli* lib, and *E. coli* lib-free: max change `<= 1.71%` precursors. |
| `kSteps = 64`, `penalty` clamp `[1e-6, 1e8]`, Newton `promise < 1e-4` | `src/cupella/_core/evidence_core.hpp` | 64 / `[1e-6, 1e8]` / `1e-4` | `INFRA/GUARD` / `HARMLESS_FLAT` | 64-bin random-walk table with exact empirical-Bayes precision and row-order-invariant all-row radix edges (`kSample` and `kFew` retired). |
| `_MOST_TURNS = 10`, monotone growth `1.005` | `src/cupella/engine.py` | 10 / 1.005 | `INFRA/GUARD` | Stops inner Judge refinement on the first `< +0.5%` step; `converged` logged in diagnostics. |

### Time-Sorted Peak Index, 3-Look Early Candidate Pruning & Order-Based DIA Recognition (`dia_core.hpp`, `evidence.py`, `evidence_core.hpp`, `calibration.py`, `engine.py`, `fdr.py`)

| Name / Expression | File | Value | Class | Audit Justification |
|---|---|---:|---|---|
| `_PILOT_PAIRS` | `src/cupella/engine.py` | 60,000 | `INFRA/TILE` | Swept `30k / 120k`: `<= 0.78%` PG change. |
| `_PILOT_PEAKS` | `src/cupella/engine.py` | 10 | `HARMLESS_FLAT` | Swept `20`: `+1.58%` precs for `+45%` runtime. |
| `_BEYOND` | `src/cupella/engine.py` | 0.005 | `HARMLESS_FLAT` | Swept `0.0025 / 0.01`: `<= 0.86%`. |
| `n_candidates` floor | `src/cupella/engine.py` | 3 | `HARMLESS_FLAT` | Swept `2 / 5`: `<= 0.60%`. |
| `_GIVEN_UP` | `src/cupella/engine.py` | `(1e-6, 1e-5)` | `HARMLESS_FLAT` | Swept `0.5x / 2x`: `<= 0.86%` / `<= 0.53%`. |
| `_OUTDONE` | `src/cupella/engine.py` | 1000 | `INFRA/GUARD` | Decoy-only blank-run tail truncation when `used_rescoring == False`. |
| `_FAR`, `_ONE_IN` | `src/cupella/evidence.py` | `0.03`, `8` | `HARMLESS_FLAT` | Exact Horvitz-Thompson ratio weight + canonical IEEE-754 SplitMix64 `e.lot`; swept `0.5x / 2x`: `<= 0.85%`. |
| `learn_promise` min fold rows / `kLooks` | `src/cupella/evidence.py`, `evidence_core.hpp` | `25`, `3` | `INFRA/GUARD` | Fold sufficiency guard matching rescoring floor; 3 structural extraction stages. |
| `MzInvertedIndex::kBins` / bin width / apex ppm radius | `src/cupella/_core/dia_core.hpp` | `200,000` / `0.01 Da` / `<= 3` scans | `INFRA/TILE` | Bit-exact `1t == Nt` time-partitioned m/z bin tiling. |
| `detect_acquisition_mode` (`min_named`, `0.1 Da` key, `top2 >= 0.75`, `coverage >= 0.65`, `AIF >= 25 Da`) | `src/cupella/calibration.py` | `12`, `10.0/1e6`, `0.75`, `0.65`, `25.0` | `INFRA/GUARD` | Separates 300w Astral (2+ cycles), staggered DIA, diaPASEF, and AIF from DDA, multi-activation HCD+CID+ETD DDA, low-complexity DDA, and Targeted PRM. |
| `pi1` lower clip (`complete=True`) | `src/cupella/fdr.py` | `1e-6` | `INFRA/GUARD` | Accommodates full-library silent-peptide denominator in `infer_protein_groups`. |

- **0.13.0 confirmation (`swath_lib_df_2_4_8_v013`):** On `0.13.0` (`MzInvertedIndex` + 3-look `Promise` gate), sweeping `ms2_tol` Student-t `df = 2, 4, 8` on SWATH library gives `21,920 (-0.19%) / 21,962 / 21,631 (-1.51%)` precursors (`0.23%–0.26%` eFDP) — confirming `0 / 9` original DIA/DDA constant cliffs remain (`HARMLESS_FLAT`).

- **0.13.0 infrastructure & auto-detection literals (`INFRA/TILE`):** `calibration.py` `1_000_000` (int64 window-key multiplier combining 0.1-Da `lo` and `hi` bounds without overflow), `0.75` (per-window top-2 successor concentration for periodic DIA vs random DDA), `0.65` (contiguous m/z union coverage separating DIA from narrow-band targeted PRM); `hgb_core.hpp` `kSubCap = 200_000` (deterministic content-hash quantile-binning row cap preserving 0-diff row-order invariance above 200,000 rows); `engine.py` `_OUTDONE = 1000` (decoy-only blank-run tail truncation when `used_rescoring == False`).

## New Constants Audited in `0.14.0` (`HEAD:src = 4836c729e6ca2073857ccee5018e3d49c4f7e5f0`, `src_sha256 = f3f16afe194a0c491633ccf511804bfe438c9517e6c9c3729f94c2cd0b373e37`, `47` files under `src/`)

### Measured `0.5x / 2x` Perturbation Sweep on Exploris 4-run HYE (`0.14.0` Baseline: `53,419` 100%-Complete Precursors, `8,002` Target PGs)

| File & Symbol | Baseline | Perturbation | 100%-Complete Precursors (`Δ%`) | 1% Target PGs | Classification |
|---|---:|---|---:|---:|---|
| `src/cupella/runs.py` `_SURE` | `0.01` | `0.005` (`0.5x`) / `0.02` (`2x`) | `53,299` (`-0.22%`) / `53,047` (`-0.70%`) | `8,002` / `8,002` | `HARMLESS_FLAT` |
| `src/cupella/runs.py` `_LIKELY` | `0.05` | `0.025` (`0.5x`) / `0.10` (`2x`) | `53,419` (`+0.00%`) / `53,419` (`+0.00%`) | `8,002` / `8,002` | `HARMLESS_FLAT` |
| `src/cupella/runs.py` `_KNOWN` | `0.02` | `0.01` (`0.5x`) / `0.04` (`2x`) | `53,412` (`-0.01%`) / `53,400` (`-0.04%`) | `8,002` / `8,002` | `HARMLESS_FLAT` |
| `src/cupella/runs.py` `_VOUCHED` | `(0.9, 0.99)` | `(0.80, 0.95)` / `(0.95, 0.995)` | `53,429` (`+0.02%`) / `53,381` (`-0.07%`) | `8,002` / `8,002` | `ACTIVE_MODERATE` |

*Classification note:* Across the 100-fold `_USUAL` sweep (`0.001..0.1`), total accepted PSMs move by `<= 1.9%` (`0.00%` on same-species `orb_human01`), while absent-peptide disjoint PSMs move up to `14%` (`133 -> 152` on `human_vs_yeast`) and remain `51%–67%` below `0.14.0` at every tested value from `0.1%` to `10%`.

### Complete Inventory of New `0.14.0` Numeric Literals (`runs.py`, `runs_core.hpp`, `survey.py`, `survey_core.hpp`, `prior_core.hpp`)

| File & Symbol / Literal | Value | Class | Role & Justification |
|---|---|---|---|
| `src/cupella/runs.py` `_SURE`, `_LIKELY` | `0.01`, `0.05` | `HARMLESS_FLAT` | Shared-anchor q-value cutoffs for cross-run RT alignment (`_LIKELY` used only when `< 40` anchors meet at `_SURE`). Verified flat above. |
| `src/cupella/runs.py` `_MEET`, `_NEAREST` | `40`, `8` | `INFRA/GUARD` | Minimum shared-anchor count (`40`) and top-8 nearest donor runs for monotone RT alignment. |
| `src/cupella/runs.py` `_KNOWN` | `0.02` | `HARMLESS_FLAT` | Least chance that the expected minute is right for which a precursor is looked for (verified flat above). |
| `src/cupella/runs.py` `_VOUCHED` | `(0.9, 0.99)` | `HARMLESS_FLAT` | Donor presence & minute confidence thresholds teaching the first second-look judge (verified flat above). |
| `src/cupella/runs.py` `_ROUNDS`, `_FEW`, `_LOST`, `_REACH` | `3`, `25`, `1e-5`, `40.0` | `INFRA/GUARD` | Second-look judge iteration count, minimum sample guard, negligible-posterior pruning share, and log-ratio clamp (`_LOG_RATIO_LIMIT`). |
| `src/cupella/runs.py` math/numerical literals | `1.027660372822083`, `1.4826`, `32`, `42`, `100`, `700.0`, `1e-300`, `1e-12`, `11400714819323198485` | `DERIVED` / `INFRA/TILE` | Median/MAD scale constants (`1.02766`, `1.4826`), Knuth hash right-shift (`>> 32`, `runs.py:263`), deterministic seed base & turn stride (`42 + f + 100 * turn`, `runs.py:208`), `exp` clamp (`700.0`), underflow guards (`1e-300`, `1e-12`), Knuth golden-ratio multiplier. |
| `src/cupella/_core/runs_core.hpp` literals | `1e-300`, `4.0` | `INFRA/TILE` | Underflow floor (`1e-300`) and effect-grid density (`K = ceil(4.0 * reach) + 1`, two effects per unit of log odds, `runs_core.hpp:29`). |
| `src/cupella/survey.py` `_COPIES`, `_NUCLEON` | `(11, -7, 19)`, `1.000495` | `DERIVED` | Averagine monoisotopic nucleon spacing (`1.000495 Da`) and disjoint shifted-nucleon empirical-null offsets (`+19` avoids `-4 ppm` overlap with `Oxidation + M+1`). |
| `src/cupella/survey.py` `_SPREADS`, `_BEST`, `_FEW`, `_TURNS` | `5.0`, `3`, `20`, `12` | `INFRA/GUARD` | `±5σ` survey RT window, top-3 candidate apex cap, minimum error count guard (`20`), and width-doubling cap (`12`, self-stopping once truncation stops falling). |
| `src/cupella/survey.py` math literals | `0.01`, `0.5`, `2.0`, `8.0` | `DERIVED` / `INFRA/GUARD` | Relative width-convergence tolerance (`abs(width / last - 1.0) < 0.01`, `survey.py:105`), midpoint tolerance guard (`0.5`), `2*sqrt(n)` significance excess (`2.0`), and Gaussian FWHM factor (`sqrt(8.0 * ln(2))`, `survey.py:103`). |
| `src/cupella/_core/survey_core.hpp` literals | `2.35482`, `3.0`, `0.01`, `0.1`, `18`, `24`, `64`, `65536`, `1e-6`, `1e-9`, `1e6` | `DERIVED` / `INFRA/TILE` | `2*sqrt(2*ln(2)) = 2.35482` Gaussian FWHM factor, missing-isotope sentinel (`3.0`), single-peak `log_gap` (`0.01`), 10%-of-apex peak descent boundary (`0.1 * top`, `survey_core.hpp:207-208`), 24-feature packed survey row, `peak_shape` default half-width cap (`65536`, `survey_core.hpp:148`), ppm scaling (`1e6`), numerical tolerances. |
| `src/cupella/engine.py` `>= 32` | `32` | `INFRA/GUARD` | Minimum 1% Sanov-KL target count matching `MatchOdds` 3-fold floor (`prior.py:179`) before fitting `MatchOdds` on unrescored (`used_rescoring == False`) runs. |


## New Constants Audited in `0.15.0` (`HEAD:src = 90d123277b902aeeac39baf86aeefce396949b4d`, `src_sha256 = 5921466937259d5054f17fdda42e48af27f83f2850960190a522fdfe777b628f`, `50` files under `src/`)

### Measured `100x` Perturbation Sweep of `_USUAL` (`0.001..0.1`) Across Same-Species and Active Wrong-Species DDA Runs

| `_USUAL` Value | `orb_human01` PSMs (`exch`) | `human_vs_ecoli` Disjoint | `human_vs_yeast` Disjoint (`exch`) | `human_vs_pombe` Disjoint (`exch`) | `hela_vs_arabidopsis` Disjoint (`exch`) | Classification |
|---:|---:|---:|---:|---:|---:|---|
| `0.001` (`0.1x`) | `173,094` (`0.0000`) | `0` | `139` (`0.0586`) | `140` (`0.0310`) | `151` (`0.0561`) | `ACTIVE_MODERATE` |
| `0.003` (`0.3x`) | `173,094` (`0.0000`) | `0` | `134` (`0.0600`) | `141` (`0.0373`) | `148` (`0.0562`) | `ACTIVE_MODERATE` |
| `0.01` (`1x`, default) | `173,094` (`0.0000`) | `0` | `133` (`0.0615`) | `133` (`0.0383`) | `151` (`0.0562`) | `ACTIVE_MODERATE` |
| `0.03` (`3x`) | `173,094` (`0.0000`) | `0` | `152` (`0.0619`) | `134` (`0.0374`) | `143` (`0.0575`) | `ACTIVE_MODERATE` |
| `0.1` (`10x`) | `173,094` (`0.0000`) | `0` | `131` (`0.0615`) | `142` (`0.0370`) | `143` (`0.0575`) | `HARMLESS_FLAT` |

### Complete Inventory of All New Literals Added in `0.15.0`

| File & Literal | Value | Classification | Role |
|---|---|---|---|
| `src/cupella/relatives.py:27` `_TEACHERS` | `2000` | `INFRA/GUARD` | Maximum confident matches used to fit fragment-observation rates. |
| `src/cupella/relatives.py:28` `_COMPARED` | `20_000` | `INFRA/GUARD` | Maximum matches weighed against 1- and 2-substitution relatives per run. |
| `src/cupella/relatives.py:29` `_ROUNDS` | `100` | `INFRA/GUARD` | Upper bound on fixed-point updates of relative exchange shares. |
| `src/cupella/relatives.py:30` `_USUAL` | `0.01` | `ACTIVE_MODERATE` | Prior residue divergence weighting 1 vs 2 substitutions (`0.00%` move on same-species runs, `<= 1.9%` total PSM move on wrong-species runs; absent-peptide counts move up to `14%` [`133 -> 152` on yeast] while remaining `51%–67%` below `0.14.0` across `0.1%–10%`). |
| `src/cupella/relatives.py:31` `_SANOV_CUT` | `-2 * log(0.01)` | `DERIVED` | Finite-sample Sanov binomial KL bound at `p0 = 0.5`, `alpha = 0.01`. |
| `src/cupella/relatives.py:50` | `>= 20`, `0.05` | `INFRA/GUARD` | Minimum confident matches before calling `fit_error_core`, else fallback chance prior `0.05`. |
| `src/cupella/relatives.py:124`, `:140`, `:144` | `52`, `0.01`, `0.5` | `INFRA/GUARD` | IEEE-754 float64 bisection step budget (`52`), initial deamidation rate (`0.01`), and upper exchange/deamidation probability cap (`0.5`). |
| `src/cupella/engine.py:3396`, `:3403` | `7.0`, `>= 20` | `INFRA/GUARD` | Round-0 direct-DIA retention-time window width in sigmas (`n_sig_rt = 7.0`, was `0.0` in 0.14.0) and minimum Round-0 anchors (`>= 20`) to fit `_OOFDiaRTModel`. |
| `src/cupella/_core/relatives.hpp:28` `kCarbonMonoxide` | `27.99491462` | `DERIVED` | Exact monoisotopic mass of CO (`b` -> `a` ion loss). |
| `src/cupella/_core/relatives.hpp:48` `kScore`, `:59` `kFrequency` | BLOSUM62 / UniProt | `DERIVED` | Published BLOSUM62 substitution scores and background amino-acid frequencies. |
| `src/cupella/_core/relatives.hpp:88`, `:90`, `:337`, `:350`, `:399` | `27`, `1e-9`, `0.99`, `1e6` | `INFRA/GUARD` | 27-slot ASCII lookup (`'A'..'Z'` + sentinel), chance probability clamp (`[1e-9, 0.99]`), and finite m/z-span / mass-shift overflow guards (`1e6`). |
| `src/cupella/_core/target_law.hpp:48`, `:59`, `:89`, `:98`, `:132`, `:151`, `:160`, `:161`, `:219`, `:255`, `:285` | `1e30`, `kParts = 64`, `kTogether = 32`, `1e-9`, `1e-12` | `INFRA/TILE` | Non-finite/overflow score clamps (`1e30`), deterministic 64-part OpenMP reduction, 32-row SIMD tile width, and Newton/Hessian damping floors (`1e-9`, `1e-12`). |

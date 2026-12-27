# CUPELLA 0.15.0 — Method & Source Pointer Map

- **Version:** `0.15.0`
- **`HEAD:src` tree:** `90d123277b902aeeac39baf86aeefce396949b4d` (`50` files under `src/`, `31` C++20 `_core` files)
- **`src_sha256`:** `5921466937259d5054f17fdda42e48af27f83f2850960190a522fdfe777b628f`

## Core Architecture & Exact Symbol Pointers

### 1. Multi-Run DIA Second Look & Empirical-Bayes Cross-Run Prior (`v0.14.0`)
- `src/cupella/runs.py:50` — `Look`: per-run first-look target summary (`pair`, `minute`, `ratio`, `areas`, `protein`, `searched`, `at_large`, `calibrated`).
- `src/cupella/runs.py:64` — `Minutes`: cross-run monotone RT alignment (`align`) and precision-weighted RT expectation (`expect`).
- `src/cupella/runs.py:119` — `OtherRuns`: leave-one-run-out empirical-Bayes precursor prior (`RunsPrior`), strictly run-isolated peak weights, and leave-one-run-out fragment-share shrinkage (`pattern`).
- `src/cupella/runs.py:189` — `judge_again`: 3-fold family-isolated `Judge` rescoring for second-look DIA/DDA candidates.
- `src/cupella/runs.py:232` — `look_again`: pair-symmetric targeted second look, 3-fold cross-fitted `ScoreRatio` calibration, settled/open Multi-Knockoff+ competition, and safe first-look retention when uncalibrated.
- `src/cupella/_core/runs_core.hpp:23` — `RunsPrior`: C++20 OpenMP bit-exact leave-one-run-out random-effect precursor presence prior.
- `src/cupella/twin.py:363` — `ref_runs_prior`: pure-Python twin reference matching `RunsPrior`.

### 2. DDA MS1 Apex Quantification & Shifted-Nucleon Survey Second Look (`v0.14.0`)
- `src/cupella/survey.py:31` — `Precursors`: precursor m/z, charge, and mobility voltage table with nucleon-shift offsets (`_COPIES = 11, -7, 19`).
- `src/cupella/survey.py:41` — `Survey`: self-calibrating MS1 mass shift, tolerance (`learn` over MS1-detected weak ions with significance & midpoint guards), and elution peak width (`_learn_width` with monotone truncation stopping).
- `src/cupella/survey.py:131` — `look_for_missing`: shifted-nucleon cross-run DDA MS1 transfer with empirical-null FDR control.
- `src/cupella/survey.py:177` — `groups_seen`: per-run protein attestation from shifted-nucleon survey scores.
- `src/cupella/_core/survey_core.hpp:44` — `Traces`: monotone isotope-envelope trace reader with local per-isotope scan pointer and finite-signal filtering.
- `src/cupella/_core/survey_core.hpp:146` — `peak_shape`: lane-bounded Gaussian elution smoothing kernel.
- `src/cupella/_core/survey_core.hpp:159` — `survey_peaks`: parallel MS1 peak detection and 3-scan `M + M+1` apex quantification.
- `src/cupella/_core/survey_core.hpp:294` — `survey_at`: peak-climbing MS1 apex quantification at identified retention times.

### 3. Unified DIA Extraction, Inverted m/z Index, Promise Gate & Compact Per-Run Storage
- `src/cupella/_core/dia_core.hpp:172` — `MzInvertedIndex`: 10 ppm bucketed inverted m/z peak index with finite/positive filtering.
- `src/cupella/_core/dia_core.hpp:497` — `DiaRunIndex`: strip-level inverted MS2 & MS1 cache with conditional `SpectraRun` lifetime for 4D ion mobility.
- `src/cupella/_core/dia_core.hpp:631` — `CandidateGate`: 3-look early candidate pruning interface.
- `src/cupella/_core/dia_core.hpp:674` — `score_dia_strip_cached`: single-strip XIC extraction, co-elution, MS1, XBY, and NNLS scoring.
- `src/cupella/_core/dia_core.hpp:2838` — `score_dia_all_strips_packed`: parallel packed DIA strip extraction (single-strip cache bound on mobility runs).
- `src/cupella/_core/dia_core.hpp:4794` — `transition_maxlfq`: row-packed compact-storage C++20 MaxLFQ protein roll-up (raw spectra released after extraction; cohort peak RAM grows `30 MiB/run` from 4 to 12 runs and `527 MiB/run` from 1 to 4 (measured in 0.14.0)).
- `src/cupella/_core/elution.hpp:154` — `take_spectra`: compact elution-window spectrum slicer.

### 4. Unified Single-Judge Rescoring, Empirical-Bayes Protein Prior & Multi-Knockoff+ FDR
- `src/cupella/evidence.py:17` — `Judge`: unified calibrated evidence scorer (monotone additive main effects + Horvitz-Thompson weighted HGB interaction residual).
- `src/cupella/evidence.py:77` — `learn_promise`: strictly fold-isolated 3-look `Promise` gate trainer.
- `src/cupella/_core/evidence_core.hpp:323` — `fit_evidence`: exact radix-sorted quantile placement, empirical-Bayes Newton solver, and SplitMix64 IEEE-754 content hash.
- `src/cupella/_core/evidence_core.hpp:510` — `PromiseGate`: label-free running log-odds candidate gate.
- `src/cupella/_core/hgb_core.hpp:526` — `FlatForest`: weighted histogram gradient boosting with equal-value tie-block quantile merging and full-column content-hash subsampling.
- `src/cupella/prior.py:42` — `ScoreRatio`: non-parametric isotonic score-to-LLR converter.
- `src/cupella/prior.py:145` — `MatchOdds`: cross-fitted connected-component protein-prior & score-ratio learner.
- `src/cupella/_core/prior_core.hpp:320` — `score_ratio`: PAVA isotonic LLR solver with lower decoy-bulk anchor `max(fitted_ratio, -log(1 + m * below.rows))` floored at `-log(1 + m * below.rows)` (`prior_core.hpp:496`).
- `src/cupella/fdr.py:14` — `multi_knockoff_qvalues`: exact `m = 3` Multi-Knockoff+ q-values.
- `src/cupella/fdr.py:299` — `infer_protein_groups`: picked parsimony protein-group inference with complete-space pruning support.

### 5. Pipeline Orchestration, Readers, Calibration, Mobility, Own-Library & Quant
- `src/cupella/engine.py:455` — `_odds_without_a_law`: OOF empirical log-odds with `m * n_searched` denominator and bounded `1e-4 * tanh` tie-breaker.
- `src/cupella/engine.py:1779` — `_precursors_by_run`: cross-run DDA MS1 quantification & survey transfer driver.
- `src/cupella/engine.py:2908` — `_reference`: fingerprint tie-broken reference run selector for multi-run library-free DIA.
- `src/cupella/engine.py:2784` — `_search_directly`: library-free DIA direct spectrum unmixing and peptide search.
- `src/cupella/engine.py:3081` — `_search_dia_pipeline`: streaming per-run extraction, pre-pruning fragment competition, experiment-wide precursor list, and cross-run `look_again`.
- `src/cupella/engine.py:1414` — `_search_dda_pipeline`: DDA search, rescoring, protein grouping, and MS1/TMT quantification.
- `src/cupella/engine.py:4205` — `search`: unified public entry point across DDA, DIA, library-free DIA, PTM, TMT, and 4D timsTOF.
- `src/cupella/calibration.py:26` — `detect_acquisition_mode`: cyclic-transition & m/z-coverage DIA vs DDA auto-detector (300-window Astral supported).
- `src/cupella/tims.py:69` — `read_tims`: native Bruker `.d` timsTOF reader with canonical mobility ordering.
- `src/cupella/_core/tims_reader.hpp:236` — `tims::read`: memory-shrunk 2D TOF-mobility centroiding reader.
- `src/cupella/_core/mzml_reader.hpp:91` — `canonicalize_run_order`: zero-copy canonical spectrum ordering with mobility tie-breaking.
- `src/cupella/_core/unmix.hpp:150` — `unmix_spectra`: chimeric precursor envelope extraction.
- `src/cupella/mobility.py:35` — `MobilityModel`: cross-fitted 1/K0 ion-mobility predictor.
- `src/cupella/own_library.py:424` — `predicted_library`: empirical + learned in-silico library builder.
- `src/cupella/library.py:181` — `load_tsv_library`: compact TSV spectral library loader.
- `src/cupella/quant.py:451` — `delayed_normalize_runs`: cross-run log2 median normalization.
- `src/cupella/_core/chemistry.hpp:148` — `compute_neutral_mass`: peptide mass and enzyme digestion definitions.
- `src/cupella/_core/bindings.cpp:1263` — `_cupella_ext`: C++20 pybind11 extension bindings.

### 6. Near-Copy Substitutions, Target-Law Competition & Two-Look Direct DIA (`v0.15.0`)
- `src/cupella/relatives.py:43` — `weigh`: BLOSUM62 1- and 2-substitution near-copy screening with Sanov binomial KL guard, monotone bisection for exchanged fraction, and sigmoid-damped conditional doubt.
- `src/cupella/relatives.py:186` — `with_relatives`: combines per-peptide near-copy doubt with decoy Multi-Knockoff+ q-values.
- `src/cupella/_core/relatives.hpp:41` — `Exchanges`: BLOSUM62 substitution index with I/L equivalence and bounded ASCII lookup.
- `src/cupella/_core/relatives.hpp:149` — `Weigher`: parallel C++20 1- and 2-substitution precursor-mass and fragment-spectrum neighbor search.
- `src/cupella/_core/target_law.hpp:117` — `TargetJudge`: C++20 3-fold isotonic target-score competition law with finite/bounded score filtering.
- `src/cupella/engine.py:3413` — `_OOFDiaRTModel`: strictly 3-fold out-of-fold Round-0 direct-DIA retention-time calibration.
- `src/cupella/own_library.py:424` — `predicted_library`: uncapped empirical-library RT/intensity/mobility prediction and library assembly.

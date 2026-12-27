#pragma once
#include "chemistry.hpp"
#include "mzml_reader.hpp"
#include "dda_core.hpp"
#include "hgb_core.hpp"
#include "ptm_core.hpp"
#include <array>
#include <bit>
#include <string>
#include <string_view>
#include <tuple>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && !defined(__SANITIZE_ADDRESS__)
#define CUPELLA_IRLS_CLONES __attribute__((target_clones("default", "avx2", "avx512f"), noinline))
#else
#define CUPELLA_IRLS_CLONES
#endif

namespace cupella {

struct DiaPeakHit {
    int32_t prec_idx = 0;
    int32_t peak_rank = 0;      // 0 = best apex
    int32_t apex_scan_idx = 0;  // index inside run
    float   rt_apex = 0.0f;
    float   fwhm_scans = 0.0f;
    uint8_t is_staggered = 0;
    // Library spectral similarity (sqrt, linear, log, Pearson, interference-resilient, rank)
    double  lib_cos = 0.0;              // raw sqrt-space Gaussian-weighted cosine
    double  lib_nsa = 0.0;              // normalized spectral contrast angle 1 - 2*acos(cos)/pi
    double  lib_cos_demux = 0.0;        // staggered-demux sqrt-space cosine
    double  lib_cos_lin_demux = 0.0;    // staggered-demux linear-space cosine
    double  lib_cos_log_demux = 0.0;    // staggered-demux log1p-space cosine
    double  lib_pearson_demux = 0.0;    // staggered-demux mean-centered Pearson (sqrt-space)
    double  lib_cos_no_top1 = 0.0;      // demux sqrt-cosine dropping single most-interfered fragment
    double  lib_cos_clipped = 0.0;      // demux sqrt-cosine capping positive excess at median ratio
    double  lib_spearman = 0.0;         // rank correlation between demux areas and library intensities
    double  lib_cos_coel = 0.0;         // sqrt-cosine of coelution-weighted demux areas
    // Fragment matching & intensity coverage
    double  n_frag_matched = 0.0;       // raw hits within apex +- 1 scan
    double  n_frag_demux = 0.0;         // fragments with demux area > 0 in [w0, w1)
    double  n_frag_apex_both = 0.0;     // fragments present in both parities within apex +- 2 scans
    double  frac_frag_demux = 0.0;      // n_frag_demux / nf
    double  matched_lib_frac_raw = 0.0; // library-intensity fraction matched (raw)
    double  matched_lib_frac_demux = 0.0; // library-intensity fraction matched (demux)
    double  n_top3_demux = 0.0;         // top-3 library fragments present in demux
    double  top_frag_rank_match = 0.0;  // 1 / (1 + lib_rank_of_strongest_demux_frag)
    // Staggered-window cycle-consistency
    double  stag_area_ratio = 0.0;      // weighted sum min(a0,a1) / sum max(a0,a1)
    double  stag_med_ratio = 0.0;       // median min(a0,a1) / max(a0,a1) over active fragments
    double  stag_spec_cos = 0.0;        // sqrt-cosine(a0, a1), invariant to edge transmission scale
    double  stag_log_ratio_mad = 0.0;   // MAD of log(a0/a1) across dual-parity fragments
    double  stag_trace_corr = 0.0;      // mean-centered Pearson of interp parity-0 vs parity-1 trace
    double  stag_demux_frac = 0.0;      // sum(demux_area) / sum(raw_area)
    // Co-elution & chromatographic peak shape
    double  coelute_med = 0.0;          // leave-one-out demux cosine median
    double  coelute_mean = 0.0;         // leave-one-out demux cosine library-weighted mean
    double  coel_p_wmean = 0.0;         // leave-one-out mean-centered Pearson (demux) weighted mean
    double  coel_p_med = 0.0;           // leave-one-out mean-centered Pearson (demux) median
    double  coel_p_top3 = 0.0;          // mean pairwise Pearson among top-3 library fragments (demux)
    double  coel_p_raw_wmean = 0.0;     // leave-one-out Pearson on raw trace (weighted mean)
    double  coel_gauss_corr = 0.0;      // Pearson of composite demux trace vs ideal Gaussian
    double  coel_peak_sym = 0.0;        // left-vs-right symmetry Pearson of composite trace
    double  apex_snr = 0.0;             // log1p apex smoothed intensity / out-of-apex background scale
    double  frag_bg_snr = 0.0;          // library-weighted log1p(apex_area / strip_bg_mean)
    double  delta_apex_sm = 0.0;        // log1p(sm_apex / max(second_best_sm, bg_scale))
    // Statistical surprise (100-Da Poisson & exact empirical strip occupancy IDF)
    double  poisson_ll = 0.0;           // 100-Da local-density Poisson LL
    double  idf_ll_raw = 0.0;           // exact out-of-apex empirical occupancy LL (raw)
    double  idf_ll_demux = 0.0;         // exact out-of-apex empirical occupancy LL (demux)
    double  idf_ll_w = 0.0;             // library-weighted empirical occupancy LL (demux)
    // Mass accuracy & temporal stability
    double  frag_rms_err = 0.0;         // Gaussian-averaged normalized RMS ppm error
    double  frag_w_abs_ppm = 0.0;       // library-weighted mean |ppm| / ms2_tol_ppm
    double  frag_med_ppm = 0.0;         // signed median ppm error (for calibration)
    double  frag_mad_ppm = 0.0;         // intra-apex MAD ppm error around frag_med_ppm
    double  frag_ppm_trace_std = 0.0;   // within-fragment temporal ppm jitter near apex
    // MS1 isotope envelope & MS1-MS2 co-elution
    double  ms1_iso_cos = 0.0;          // Gaussian-weighted [M0, M+1, M+2] vs Averagine cosine
    double  ms1_ms2_coelute = 0.0;      // mean-centered Pearson(MS1 M0, MS2 comp) across [w0, w1)
    double  ms1_iso_coelute = 0.0;      // mean-centered Pearson(MS1 M0, MS1 M+1) across [w0, w1)
    double  ms1_m1_frac = 0.0;          // I_{M-1} / (I_{M-1} + I_{M0}) pre-isotope interference
    double  ms1_ppm = 0.0;              // Gaussian-weighted mean M0 ppm error
    double  ms1_area = 0.0;             // Gaussian-weighted M0 + M+1 area
    double  ms1_bg_snr = 0.0;           // log1p(ms1_area / out-of-apex M0 strip background)
    double  xic_area = 0.0;             // Gaussian-weighted integrated demux MS2 area
    double  rank_score = 0.0;           // initial symmetric composite ranking score
    // Complementary theoretical b/y ion support (outside top library transitions)
    double  xby_n_hit = 0.0;
    double  xby_frac = 0.0;
    double  xby_n_both = 0.0;
    double  xby_idf_ll = 0.0;
    double  xby_hyperscore = 0.0;
    double  xby_series_cont = 0.0;
    double  xby_coel_p = 0.0;
    double  xby_gauss_corr = 0.0;
    double  xby_ppm_rms = 1.0;
    double  xby_int_frac = 0.0;
    // Explained MS2 TIC, spectral log-ratio dispersion, sub-scan RT dispersion & MS1-MS2 ratio
    double  lib_int_frac = 0.0;
    double  lib_log_ratio_mad = 0.0;
    double  frag_rt_disp = 0.0;
    double  ms1_ms2_rt_diff = 0.0;
    double  ms1_ms2_area_ratio = 0.0;
    // Joint chimeric NNLS fragment deconvolution (Lawson-Hanson)
    double  nnls_frac = 1.0;
    double  nnls_cos = 0.0;
    double  nnls_interf_frac = 0.0;
    double  nnls_r2_gain = 0.0;
    double  nnls_n_comp = 0.0;
    // Full-spectrum (0..nf-1, up to 12) and secondary-tier (6..nf-1) transition features
    double  all_lib_cos_demux = 0.0;
    double  all_lib_cos_lin_demux = 0.0;
    double  all_lib_cos_log_demux = 0.0;
    double  all_n_matched = 0.0;
    double  all_n_demux = 0.0;
    double  all_matched_lib_frac_demux = 0.0;
    double  all_idf_dem = 0.0;
    double  all_idf_w = 0.0;
    double  all_coel_p_wmean = 0.0;
    double  all_frag_bg_snr = 0.0;
    double  all_w_abs_ppm = 1.0;
    double  sec_n_demux = 0.0;
    double  sec_n_both = 0.0;
    double  sec_idf_dem = 0.0;
    double  sec_idf_w = 0.0;
    double  sec_coel_p = 0.0;
    double  sec_w_abs_ppm = 1.0;
    // MS1 temporal/isotope fidelity & apex spectral consistency
    double  ms1_ppm_trace_std = 1.0;
    double  ms1_iso_m1_err = 1.0;
    double  ms1_m0_frac_scans = 0.0;
    double  ms1_m1_frac_scans = 0.0;
    double  coel_apex_spec_cos = 0.0;
    // Smooth Student-t / Cauchy mass-accuracy log-likelihoods (preserve precision at wide MS2 tol)
    double  frag_mass_ll = 0.0;
    double  all_frag_mass_ll = 0.0;
    double  frag_tight_frac = 0.0;
    // Strictly T/D-blind fragment-level competition against stronger co-eluting peaks
    double  comp_n_unshared = 0.0;
    double  comp_frac_unshared = 0.0;
    double  comp_n_shared_stronger = 0.0;
    double  comp_score_gap = 20.0;
    // Fragment log-ratio interference asymmetry & strictly T/D-blind same-apex alias crowding
    double  rdev_max_exc = 0.0;
    double  rdev_min_def = 0.0;
    double  rdev_frac_exc2 = 0.0;
    double  rdev_skew = 0.0;
    double  sa_gap = 0.0;
    double  sa_is_dom = 0.5;
    double  sa_log_cnt = 0.0;
    // Mobility: what most fragments have, how far they are from it on average, and that of the precursor in the survey scans (0: not seen)
    float mobility = 0.0f, mobility_spread = 0.0f, mobility_survey = 0.0f;
    // Internal local precursor index (used during strip NNLS, not exported as feature)
    int32_t local_pi = 0;
    // Per-fragment Gaussian-weighted integrated demux areas (up to 12 top transitions)
    float   frag_areas[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
};

// The peaks of a subset of the spectra by m/z bin and, within a bin, by time: a look at a stretch of the gradient reads no others.
struct MzInvertedIndex {
    static constexpr size_t kBins = 200000;             // of 0.01 Da; the last one holds all above
    struct Peak { float above, mobility, signal; int32_t t; };      // m/z above the start of the bin
    int64_t n_scans = 0;
    std::vector<float> scan_rt;
    std::vector<int32_t> first;                         // peak of every bin
    std::vector<Peak> peak;
    bool has_mobility = false;

    static size_t bin(double mz) noexcept { return static_cast<size_t>(detail::clamp_bin(mz * 100.0, static_cast<int>(kBins))); }
    static double start(size_t bin) noexcept { return 0.01 * static_cast<double>(bin); }
    // f(peak, its m/z) for all peaks from `lo` to `hi` in the scans [from, to).
    template <typename F>
    void visit(double lo, double hi, int32_t from, int32_t to, F&& f) const {
        if (peak.empty() || !(lo <= hi)) return;
        for (size_t b = bin(lo), last = bin(hi); b <= last; ++b) {
            const double base = start(b);
            const float above = static_cast<float>(lo - base), below = static_cast<float>(hi - base);
            const Peak* const end = peak.data() + first[b + 1];
            for (const Peak* p = std::partition_point(peak.data() + first[b], end, [&](const Peak& q) { return q.t < from; }); p != end && p->t < to; ++p)
                if (p->above >= above && p->above <= below) f(*p, base + static_cast<double>(p->above));
        }
    }
};

// All threads fill the index, each with a stretch of time, so that every bin is in the order of time.
inline MzInvertedIndex build_mz_inverted_index(const SpectraRun& run, const int32_t* scans, int64_t n_scans, int n_threads = 1) {
    constexpr size_t bins = MzInvertedIndex::kBins;
    MzInvertedIndex idx;
    idx.n_scans = n_scans;
    idx.has_mobility = !run.mobility.empty();
    if (n_scans <= 0) return idx;
    for (int64_t t = 0; t < n_scans; ++t) idx.scan_rt.push_back(run.rt_min[static_cast<size_t>(scans[t])]);
    const size_t parts = static_cast<size_t>(std::clamp<int64_t>(n_threads, 1, n_scans));
    std::vector<std::vector<int32_t>> next(parts, std::vector<int32_t>(bins, 0));       // peaks per bin, then the place of the next one
    const auto each = [&](size_t part, auto&& f) {
        for (int64_t t = n_scans * static_cast<int64_t>(part) / static_cast<int64_t>(parts); t < n_scans * static_cast<int64_t>(part + 1) / static_cast<int64_t>(parts); ++t)
            for (int64_t p = run.offsets[static_cast<size_t>(scans[t])]; p < run.offsets[static_cast<size_t>(scans[t]) + 1]; ++p) {
                const size_t pu = static_cast<size_t>(p);
                const double mz = run.mz[pu];
                const float sig = run.intensity[pu];
                if (!(sig > 0.0f) || !std::isfinite(sig) || !std::isfinite(mz) || !(mz > 0.0 && mz < 1e6) || (idx.has_mobility && !std::isfinite(run.mobility[pu]))) continue;
                const size_t bin = MzInvertedIndex::bin(mz);
                f(next[part][bin], bin, t, pu);
            }
    };
#ifdef _OPENMP
    #pragma omp parallel for num_threads(static_cast<int>(parts)) schedule(static, 1)
#endif
    for (int64_t part = 0; part < static_cast<int64_t>(parts); ++part) each(static_cast<size_t>(part), [](int32_t& n, size_t, int64_t, size_t) { ++n; });
    int64_t total = 0;
    idx.first.assign(bins + 1, 0);
    for (size_t b = 0; b < bins; ++b) {
        for (auto& n : next) { const int32_t here = n[b]; n[b] = static_cast<int32_t>(total); total += here; }
        if (total > std::numeric_limits<int32_t>::max()) throw std::length_error("too many peaks in one isolation window");
        idx.first[b + 1] = static_cast<int32_t>(total);
    }
    idx.peak.resize(static_cast<size_t>(total));
#ifdef _OPENMP
    #pragma omp parallel for num_threads(static_cast<int>(parts)) schedule(static, 1)
#endif
    for (int64_t part = 0; part < static_cast<int64_t>(parts); ++part)
        each(static_cast<size_t>(part), [&](int32_t& at, size_t bin, int64_t t, size_t p) {
            idx.peak[static_cast<size_t>(at++)] = {static_cast<float>(run.mz[p] - MzInvertedIndex::start(bin)), idx.has_mobility ? run.mobility[p] : 0.0f, run.intensity[p], static_cast<int32_t>(t)};
        });
    return idx;
}

namespace dia_detail {

// Co-eluting fits use the same rows with and without the query column.
// Cache the sufficient statistics once, in the original row order. The
// projected gradient still uses A.T * (b - A*x), not the rounded shortcut
// A.T*b - (A.T*A)*x. Empty entries never contribute to a finite fit.
template<int Columns, int Transitions>
struct PeakNnls {
    static constexpr int Rows = Columns * Transitions;
    int rows, first;
    const double* y;
    double gram[Columns][Columns];
    double at_y[Columns];
    int offset[Rows + 1];
    int index[Rows * Columns];
    double value[Rows * Columns];

    void build(const double* a, const double* b, int m, int n) noexcept {
        y = b;
        first = 0;
        rows = m;
        for (int j = 0; j < n; ++j) {
            at_y[j] = 0.0;
            std::fill(gram[j] + j, gram[j] + n, 0.0);
        }
        int z = 0;
        for (int r = 0; r < m; ++r) {
            offset[r] = z;
            for (int j = 0; j < n; ++j) {
                const double x = a[r * n + j];
                if (x == 0.0) continue;
                index[z] = j;
                value[z++] = x;
                at_y[j] += x * b[r];
                for (int p = offset[r]; p < z; ++p) gram[index[p]][j] += value[p] * x;
            }
        }
        offset[m] = z;
    }
    double rhs(int c) const noexcept { return at_y[c + first]; }
    double dot(int i, int j) const noexcept { return gram[i + first][j + first]; }
    void project(const std::vector<double>& x, const std::vector<uint8_t>&,
                 std::vector<double>& w) const noexcept {
        std::fill(w.begin(), w.end(), 0.0);
        for (int r = 0; r < rows; ++r) {
            int p = offset[r];
            const int end = offset[r + 1];
            if (p < end && index[p] < first) ++p;
            double v = 0.0;
            for (int k = p; k < end; ++k) v += value[k] * x[static_cast<size_t>(index[k] - first)];
            const double residual = y[r] - v;
            for (int k = p; k < end; ++k) w[static_cast<size_t>(index[k] - first)] += value[k] * residual;
        }
    }
};

inline double pearson_corr(const double* x, const double* y, int64_t n) noexcept {
    if (n < 3) return 0.0;
    double sx = 0.0, sy = 0.0;
    for (int64_t i = 0; i < n; ++i) { sx += x[i]; sy += y[i]; }
    double inv_n = 1.0 / static_cast<double>(n);
    double mx = sx * inv_n, my = sy * inv_n;
    double num = 0.0, dx2 = 0.0, dy2 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double dx = x[i] - mx;
        double dy = y[i] - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    if (dx2 <= 1e-24 || dy2 <= 1e-24) return 0.0;
    return std::clamp(num / std::sqrt(dx2 * dy2), -1.0, 1.0);
}

inline double spearman_small(const double* x, const double* y, int64_t n) noexcept {
    if (n < 3) return 0.0;
    double rx[16], ry[16];
    int64_t m = n < 16 ? n : 16;
    auto avg_ranks = [m](const double* a, double* r) {
        for (int64_t i = 0; i < m; ++i) {
            int64_t lt = 0, eq = 0;
            for (int64_t j = 0; j < m; ++j) {
                if (a[j] < a[i]) ++lt;
                else if (a[j] == a[i]) ++eq;
            }
            r[i] = static_cast<double>(lt) + 0.5 * static_cast<double>(eq - 1);
        }
    };
    avg_ranks(x, rx);
    avg_ranks(y, ry);
    return pearson_corr(rx, ry, m);
}

inline double median_inplace(std::vector<double>& v) noexcept {
    if (v.empty()) return 0.0;
    size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    double hi = v[mid];
    if (v.size() % 2 == 1) return hi;
    auto lo_it = std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (*lo_it + hi);
}

struct SparseFragHit {
    int32_t lt;
    float   inten;
    float   ppm;
};

} // namespace dia_detail

struct DiaStripCache {
    static constexpr int N_RHO_BINS = 40;
    static constexpr double RHO_BIN_W = 100.0;
    int64_t n_win_scans = 0;
    std::vector<int32_t> win_scans;
    MzInvertedIndex ms2_idx;
    std::vector<float> scan_rho;
    std::vector<double> scan_tic;
    std::vector<uint8_t> par;
    bool is_staggered = false;
    std::vector<int32_t> opp_prev, opp_next;
    std::vector<float> opp_wp, opp_wn;
    std::vector<int32_t> win_to_ms1;
    double med_dt = 0.05;
    std::vector<double> below;                  // share of the peaks at a lower mobility than k / 1000; empty if not measured
    float mobility_lo = 0.0f, mobility_hi = 0.0f;       // of all peaks

    double share_between(float lo, float hi) const noexcept {
        if (below.empty()) return 1.0;
        const auto at = [&](float m) noexcept { return below[static_cast<size_t>(std::clamp(static_cast<int>(m * 1000.0f), 0, static_cast<int>(below.size()) - 1))]; };
        return std::max(1e-3, at(hi) - at(lo));
    }
};

inline DiaStripCache build_dia_strip_cache(
    const SpectraRun& run,
    const int32_t* win_scans,
    int64_t n_win_scans,
    const int8_t* win_parity,
    const MzInvertedIndex& ms1_idx,
    int n_threads = 1
) {
    DiaStripCache sc;
    sc.n_win_scans = n_win_scans;
    if (n_win_scans < 3) return sc;
    sc.win_scans.assign(win_scans, win_scans + n_win_scans);
    sc.ms2_idx = build_mz_inverted_index(run, win_scans, n_win_scans, n_threads);
    const std::vector<float>& win_rt = sc.ms2_idx.scan_rt;
    if (sc.ms2_idx.has_mobility && !sc.ms2_idx.peak.empty()) {
        std::vector<int64_t> count(3001, 0);
        sc.mobility_lo = std::numeric_limits<float>::infinity(); sc.mobility_hi = -sc.mobility_lo;
        for (const auto& q : sc.ms2_idx.peak) {
            ++count[static_cast<size_t>(std::clamp(static_cast<int>(q.mobility * 1000.0f) + 1, 1, 3000))];
            sc.mobility_lo = std::min(sc.mobility_lo, q.mobility); sc.mobility_hi = std::max(sc.mobility_hi, q.mobility);
        }
        int64_t seen = 0;
        for (const int64_t n : count) { seen += n; sc.below.push_back(static_cast<double>(seen) / static_cast<double>(sc.ms2_idx.peak.size())); }
    }

    sc.scan_rho.assign(static_cast<size_t>(n_win_scans) * DiaStripCache::N_RHO_BINS, 0.005f);
    sc.scan_tic.assign(static_cast<size_t>(n_win_scans), 0.0);
    for (int64_t t = 0; t < n_win_scans; ++t) {
        int32_t s = win_scans[t];
        int64_t lo = run.offsets[static_cast<size_t>(s)];
        int64_t hi = run.offsets[static_cast<size_t>(s + 1)];
        float* row = sc.scan_rho.data() + static_cast<size_t>(t) * DiaStripCache::N_RHO_BINS;
        double tic = 0.0;
        for (int64_t p = lo; p < hi; ++p) {
            int b = detail::in_range_bin(run.mz[static_cast<size_t>(p)] / DiaStripCache::RHO_BIN_W, DiaStripCache::N_RHO_BINS);
            if (b >= 0) row[b] += static_cast<float>(1.0 / DiaStripCache::RHO_BIN_W);
            tic += static_cast<double>(run.intensity[static_cast<size_t>(p)]);
        }
        sc.scan_tic[static_cast<size_t>(t)] = tic;
    }

    sc.par.assign(static_cast<size_t>(n_win_scans), 0);
    int64_t n_par0 = 0, n_par1 = 0;
    if (win_parity != nullptr) {
        for (int64_t t = 0; t < n_win_scans; ++t) {
            uint8_t p = win_parity[t] != 0 ? 1 : 0;
            sc.par[static_cast<size_t>(t)] = p;
            if (p == 0) ++n_par0; else ++n_par1;
        }
    } else {
        n_par0 = n_win_scans;
    }
    sc.is_staggered = (n_par0 >= 2 && n_par1 >= 2);
    sc.opp_prev.assign(static_cast<size_t>(n_win_scans), -1);
    sc.opp_next.assign(static_cast<size_t>(n_win_scans), -1);
    sc.opp_wp.assign(static_cast<size_t>(n_win_scans), 0.0f);
    sc.opp_wn.assign(static_cast<size_t>(n_win_scans), 0.0f);
    if (sc.is_staggered) {
        int32_t last_seen[2] = {-1, -1};
        for (int64_t t = 0; t < n_win_scans; ++t) {
            uint8_t p = sc.par[static_cast<size_t>(t)];
            sc.opp_prev[static_cast<size_t>(t)] = last_seen[1 - p];
            last_seen[p] = static_cast<int32_t>(t);
        }
        int32_t next_seen[2] = {-1, -1};
        for (int64_t t = n_win_scans - 1; t >= 0; --t) {
            uint8_t p = sc.par[static_cast<size_t>(t)];
            sc.opp_next[static_cast<size_t>(t)] = next_seen[1 - p];
            next_seen[p] = static_cast<int32_t>(t);
        }
        for (int64_t t = 0; t < n_win_scans; ++t) {
            int32_t ip = sc.opp_prev[static_cast<size_t>(t)];
            int32_t in = sc.opp_next[static_cast<size_t>(t)];
            if (ip >= 0 && in >= 0) {
                float rt = win_rt[static_cast<size_t>(t)];
                float rp = win_rt[static_cast<size_t>(ip)];
                float rn = win_rt[static_cast<size_t>(in)];
                float denom = rn - rp;
                if (denom > 1e-6f) {
                    float wn = std::clamp((rt - rp) / denom, 0.0f, 1.0f);
                    sc.opp_wn[static_cast<size_t>(t)] = wn;
                    sc.opp_wp[static_cast<size_t>(t)] = 1.0f - wn;
                } else {
                    sc.opp_wp[static_cast<size_t>(t)] = 0.5f;
                    sc.opp_wn[static_cast<size_t>(t)] = 0.5f;
                }
            } else if (ip >= 0) {
                sc.opp_wp[static_cast<size_t>(t)] = 1.0f;
            } else if (in >= 0) {
                sc.opp_wn[static_cast<size_t>(t)] = 1.0f;
            }
        }
    }

    const int64_t n_ms1 = ms1_idx.n_scans;
    const std::vector<float>& ms1_rt = ms1_idx.scan_rt;
    sc.win_to_ms1.assign(static_cast<size_t>(n_win_scans), -1);
    for (int64_t t = 0; t < n_win_scans; ++t) {
        if (n_ms1 == 0) break;
        float r = win_rt[static_cast<size_t>(t)];
        auto it = std::lower_bound(ms1_rt.begin(), ms1_rt.end(), r);
        if (it == ms1_rt.begin()) sc.win_to_ms1[static_cast<size_t>(t)] = 0;
        else if (it == ms1_rt.end()) sc.win_to_ms1[static_cast<size_t>(t)] = static_cast<int32_t>(n_ms1 - 1);
        else {
            int64_t i1 = it - ms1_rt.begin();
            int64_t i0 = i1 - 1;
            sc.win_to_ms1[static_cast<size_t>(t)] = (r - ms1_rt[static_cast<size_t>(i0)] <= ms1_rt[static_cast<size_t>(i1)] - r)
                                                    ? static_cast<int32_t>(i0) : static_cast<int32_t>(i1);
        }
    }

    std::vector<double> dts;
    dts.reserve(static_cast<size_t>(std::min<int64_t>(n_win_scans, 512)));
    int64_t dt_step = std::max<int64_t>(1, (n_win_scans - 1) / 512);
    for (int64_t t = 0; t + 1 < n_win_scans; t += dt_step) {
        double dt = static_cast<double>(win_rt[static_cast<size_t>(t + 1)] - win_rt[static_cast<size_t>(t)]);
        if (dt > 0.0) dts.push_back(dt);
    }
    sc.med_dt = dts.empty() ? 0.05 : dia_detail::median_inplace(dts);
    return sc;
}

struct DiaRunIndex {
    MzInvertedIndex ms1_idx;
    std::vector<DiaStripCache> strips;
    // Of a run with mobilities, whose peaks fill the memory, a window is indexed while it is searched. `run` is null for others.
    const SpectraRun* run = nullptr;
    std::vector<std::vector<int8_t>> parity;

    DiaStripCache strip(size_t k, int n_threads) const {
        const DiaStripCache& s = strips[k];
        return build_dia_strip_cache(*run, s.win_scans.data(), s.n_win_scans, parity[k].empty() ? nullptr : parity[k].data(), ms1_idx, n_threads);
    }
};

inline MzInvertedIndex build_ms1_inverted_index(const SpectraRun& run, const int32_t* ms1_scans, int64_t n_ms1_scans, int n_threads = 1);

inline DiaRunIndex build_dia_run_index(
    const SpectraRun& run,
    const int32_t* ms1_scans,
    int64_t n_ms1_scans,
    const std::vector<const int32_t*>& strip_scans,
    const std::vector<int64_t>& strip_lens,
    const std::vector<const int8_t*>& strip_parity,
    int n_threads = 0
) {
    DiaRunIndex ridx;
#ifdef _OPENMP
    const int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#else
    const int nt = 1;
    (void)n_threads;
#endif
    ridx.ms1_idx = build_ms1_inverted_index(run, ms1_scans, n_ms1_scans, nt);
    const size_t ns = strip_scans.size();
    ridx.strips.resize(ns);
    if (!run.mobility.empty()) {
        ridx.run = &run;
        ridx.parity.resize(ns);
        for (size_t i = 0; i < ns; ++i) {
            ridx.strips[i].n_win_scans = strip_lens[i];
            ridx.strips[i].win_scans.assign(strip_scans[i], strip_scans[i] + strip_lens[i]);
            if (strip_parity[i] != nullptr) ridx.parity[i].assign(strip_parity[i], strip_parity[i] + strip_lens[i]);
        }
        return ridx;
    }
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(ns); ++i) {
        size_t iu = static_cast<size_t>(i);
        ridx.strips[iu] = build_dia_strip_cache(run, strip_scans[iu], strip_lens[iu], strip_parity[iu], ridx.ms1_idx);
    }
    return ridx;
}

static constexpr int64_t kDiaPackedNFeatCore = 108;

struct PackedDiaHits {
    size_t n = 0;
    std::vector<int32_t> prec_idx, peak_rank, apex_scan_idx;
    std::vector<float> rt_apex, fwhm_scans;
    std::vector<uint8_t> is_staggered;
    std::vector<double> rank_score;
    std::vector<float> frag_med_ppm, frag_mad_ppm, ms1_ppm, ms1_area, xic_area;
    std::vector<float> frag_areas; // n * 12
    std::vector<float> X_base;     // n * 101
    std::vector<float> mobility;   // n * 3, or empty: see DiaPeakHit
};

// The columns that judge a candidate.
inline void candidate_columns(const DiaPeakHit& h, double inv_ms2, double inv_ms1, float* row) noexcept {
    auto sf = [](double v) noexcept -> float {
        if (!std::isfinite(v)) return 0.0f;
        constexpr double kMaxF = static_cast<double>(std::numeric_limits<float>::max());
        return static_cast<float>(std::clamp(v, -kMaxF, kMaxF));
    };
    int c = 0;
    row[c++] = sf(h.lib_cos); row[c++] = sf(h.lib_nsa); row[c++] = sf(h.lib_cos_demux); row[c++] = sf(h.lib_cos_lin_demux);
    row[c++] = sf(h.lib_cos_log_demux); row[c++] = sf(h.lib_pearson_demux); row[c++] = sf(h.lib_cos_no_top1);
    row[c++] = sf(h.lib_cos_clipped); row[c++] = sf(h.lib_spearman); row[c++] = sf(h.lib_cos_coel);
    row[c++] = sf(h.n_frag_matched); row[c++] = sf(h.n_frag_demux); row[c++] = sf(h.n_frag_apex_both); row[c++] = sf(h.frac_frag_demux);
    row[c++] = sf(h.matched_lib_frac_raw); row[c++] = sf(h.matched_lib_frac_demux); row[c++] = sf(h.n_top3_demux); row[c++] = sf(h.top_frag_rank_match);
    row[c++] = sf(h.stag_area_ratio); row[c++] = sf(h.stag_med_ratio); row[c++] = sf(h.stag_spec_cos);
    row[c++] = sf(h.stag_log_ratio_mad); row[c++] = sf(h.stag_trace_corr); row[c++] = sf(h.stag_demux_frac);
    row[c++] = sf(h.coelute_med); row[c++] = sf(h.coelute_mean); row[c++] = sf(h.coel_p_wmean); row[c++] = sf(h.coel_p_med);
    row[c++] = sf(h.coel_p_top3); row[c++] = sf(h.coel_p_raw_wmean); row[c++] = sf(h.coel_gauss_corr); row[c++] = sf(h.coel_peak_sym);
    row[c++] = sf(h.apex_snr); row[c++] = sf(h.frag_bg_snr); row[c++] = sf(h.delta_apex_sm);
    row[c++] = sf(h.poisson_ll); row[c++] = sf(h.idf_ll_raw); row[c++] = sf(h.idf_ll_demux); row[c++] = sf(h.idf_ll_w);
    row[c++] = sf(h.frag_rms_err); row[c++] = sf(h.frag_w_abs_ppm);
    row[c++] = sf(std::abs(h.frag_med_ppm) * inv_ms2); row[c++] = sf(h.frag_mad_ppm * inv_ms2); row[c++] = sf(h.frag_ppm_trace_std);
    row[c++] = sf(h.ms1_iso_cos); row[c++] = sf(h.ms1_ms2_coelute); row[c++] = sf(h.ms1_iso_coelute); row[c++] = sf(h.ms1_m1_frac);
    row[c++] = sf((h.ms1_area > 0.0) ? (std::abs(h.ms1_ppm) * inv_ms1) : 3.0);
    row[c++] = sf(h.ms1_bg_snr); row[c++] = sf(std::log1p(std::max(0.0, h.xic_area))); row[c++] = sf(std::log1p(std::max(0.0, h.ms1_area)));
    row[c++] = sf(h.xby_n_hit); row[c++] = sf(h.xby_frac); row[c++] = sf(h.xby_n_both); row[c++] = sf(h.xby_idf_ll);
    row[c++] = sf(h.xby_hyperscore); row[c++] = sf(h.xby_series_cont); row[c++] = sf(h.xby_coel_p); row[c++] = sf(h.xby_gauss_corr);
    row[c++] = sf(h.xby_ppm_rms); row[c++] = sf(h.xby_int_frac);
    row[c++] = sf(h.lib_int_frac); row[c++] = sf(h.lib_log_ratio_mad); row[c++] = sf(h.frag_rt_disp);
    row[c++] = sf(h.ms1_ms2_rt_diff); row[c++] = sf(h.ms1_ms2_area_ratio);
    row[c++] = sf(h.nnls_frac); row[c++] = sf(h.nnls_cos); row[c++] = sf(h.nnls_interf_frac); row[c++] = sf(h.nnls_r2_gain); row[c++] = sf(h.nnls_n_comp);
    row[c++] = sf(h.all_lib_cos_demux); row[c++] = sf(h.all_lib_cos_lin_demux); row[c++] = sf(h.all_lib_cos_log_demux);
    row[c++] = sf(h.all_n_matched); row[c++] = sf(h.all_n_demux); row[c++] = sf(h.all_matched_lib_frac_demux);
    row[c++] = sf(h.all_idf_dem); row[c++] = sf(h.all_idf_w); row[c++] = sf(h.all_coel_p_wmean); row[c++] = sf(h.all_frag_bg_snr); row[c++] = sf(h.all_w_abs_ppm);
    row[c++] = sf(h.sec_n_demux); row[c++] = sf(h.sec_n_both); row[c++] = sf(h.sec_idf_dem); row[c++] = sf(h.sec_idf_w); row[c++] = sf(h.sec_coel_p); row[c++] = sf(h.sec_w_abs_ppm);
    row[c++] = sf(h.ms1_ppm_trace_std); row[c++] = sf(h.ms1_iso_m1_err); row[c++] = sf(h.ms1_m0_frac_scans); row[c++] = sf(h.ms1_m1_frac_scans); row[c++] = sf(h.coel_apex_spec_cos);
    row[c++] = sf(h.comp_n_unshared); row[c++] = sf(h.comp_frac_unshared); row[c++] = sf(h.comp_n_shared_stronger); row[c++] = sf(h.comp_score_gap);
    row[c++] = sf(h.frag_mass_ll); row[c++] = sf(h.all_frag_mass_ll); row[c++] = sf(h.frag_tight_frac);
    row[c++] = sf(h.rdev_max_exc); row[c++] = sf(h.rdev_min_def); row[c++] = sf(h.rdev_frac_exc2); row[c++] = sf(h.rdev_skew);
    row[c++] = sf(h.sa_gap); row[c++] = sf(h.sa_is_dom); row[c++] = sf(h.sa_log_cnt);
}

inline void pack_dia_hit_row(
    const DiaPeakHit& h, size_t i,
    double inv_ms2, double inv_ms1,
    int32_t* p_pi, int32_t* p_pr, int32_t* p_as,
    float* p_rt, float* p_fw, uint8_t* p_is, double* p_rs,
    float* p_fmp, float* p_fma, float* p_mp, float* p_ma, float* p_xa,
    float* p_fa, float* p_X
) noexcept {
    auto sf = [](double v) noexcept -> float {
        if (!std::isfinite(v)) return 0.0f;
        constexpr double kMaxF = static_cast<double>(std::numeric_limits<float>::max());
        return static_cast<float>(std::clamp(v, -kMaxF, kMaxF));
    };
    p_pi[i] = h.prec_idx; p_pr[i] = h.peak_rank; p_as[i] = h.apex_scan_idx;
    p_rt[i] = h.rt_apex; p_fw[i] = h.fwhm_scans; p_is[i] = h.is_staggered;
    p_rs[i] = std::isfinite(h.rank_score) ? h.rank_score : 0.0;
    p_fmp[i] = sf(h.frag_med_ppm); p_fma[i] = sf(h.frag_mad_ppm);
    p_mp[i] = sf(h.ms1_ppm); p_ma[i] = sf(h.ms1_area); p_xa[i] = sf(h.xic_area);
    for (int f = 0; f < 12; ++f) p_fa[i * 12 + static_cast<size_t>(f)] = sf(static_cast<double>(h.frag_areas[f]));
    candidate_columns(h, inv_ms2, inv_ms1, p_X + i * static_cast<size_t>(kDiaPackedNFeatCore));
}

// Looks at every candidate while its columns are computed, before it meets the others: after its spectrum (look 0), the traces of
// its fragments (1), and the survey scans and further ions (2). Says each time whether the candidate is still worth the work, and
// updates a local running log-odds score without altering the label-free rank_score.
struct CandidateGate {
    virtual ~CandidateGate() = default;
    virtual bool promising(const DiaPeakHit& h, int look, double& z) const noexcept = 0;
};

inline PackedDiaHits pack_dia_hits_vec(const std::vector<DiaPeakHit>& hits, double ms2_tol_ppm, double ms1_sig_ppm, bool with_mobility = false, [[maybe_unused]] int n_threads = 1) {
    PackedDiaHits p;
    const size_t n = hits.size();
    p.n = n;
    if (n == 0) return p;
    if (with_mobility) {
        p.mobility.reserve(3 * n);
        for (const DiaPeakHit& h : hits) p.mobility.insert(p.mobility.end(), {h.mobility, h.mobility_spread, h.mobility_survey});
    }
    p.prec_idx.resize(n); p.peak_rank.resize(n); p.apex_scan_idx.resize(n);
    p.rt_apex.resize(n); p.fwhm_scans.resize(n); p.is_staggered.resize(n);
    p.rank_score.resize(n);
    p.frag_med_ppm.resize(n); p.frag_mad_ppm.resize(n); p.ms1_ppm.resize(n); p.ms1_area.resize(n); p.xic_area.resize(n);
    p.frag_areas.resize(n * 12);
    p.X_base.resize(n * static_cast<size_t>(kDiaPackedNFeatCore));
    const double inv_ms2 = 1.0 / std::max(1.0, ms2_tol_ppm);
    const double inv_ms1 = 1.0 / std::max(1.0, ms1_sig_ppm);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(n_threads) schedule(static) if (n_threads > 1)
#endif
    for (int64_t row = 0; row < static_cast<int64_t>(n); ++row) {
        const size_t i = static_cast<size_t>(row);
        pack_dia_hit_row(
            hits[i], i, inv_ms2, inv_ms1,
            p.prec_idx.data(), p.peak_rank.data(), p.apex_scan_idx.data(),
            p.rt_apex.data(), p.fwhm_scans.data(), p.is_staggered.data(), p.rank_score.data(),
            p.frag_med_ppm.data(), p.frag_mad_ppm.data(), p.ms1_ppm.data(), p.ms1_area.data(), p.xic_area.data(),
            p.frag_areas.data(), p.X_base.data()
        );
    }
    return p;
}

// Extract XICs and score top_p elution apexes for a single DIA isolation strip's precursors.
// win_scans: sorted (by RT) global scan indices belonging to this isolation strip.
// win_parity: optional (nullptr or length n_win_scans) 0/1 parity tag for staggered windows.
// ms1_idx_ptr: optional prebuilt MzInvertedIndex over ms1_scans (if nullptr, built from ms1_scans).
// Disjoint-slice parallel over precursors: 1t == Nt byte-identical!
inline std::vector<DiaPeakHit> score_dia_strip_cached(
    const DiaStripCache& sd,
    const MzInvertedIndex& ms1_idx,
    int64_t n_prec,
    const int32_t* prec_global_idx,
    const double* prec_mz,
    const int32_t* prec_charge,
    const float* rt_lo,
    const float* rt_hi,
    const int64_t* frag_offsets,
    const double* frag_mz,
    const float* frag_int,
    double ms2_tol_ppm,
    double ms2_shift_ppm,
    double ms1_tol_ppm,
    double ms1_shift_ppm,
    double sigma_scans,
    int top_p,
    int n_threads = 0,
    double raw_pick_mix = 0.25,
    const int32_t* prec_pair_id = nullptr,
    const char* seq_buf = nullptr,
    const int32_t* seq_off = nullptr,
    const uint8_t* use_xby = nullptr,
    bool run_nnls = true,
    const float* prec_pred_rt = nullptr,
    double rt_sigma = 0.0,
    int min_frag_hits = 3,
    double ms2_sig_ppm = 2.0,
    bool direct_global_arrays = false,
    const float* mobility_lo = nullptr,         // where the ions of every precursor are looked for, if the run measures mobility
    const float* mobility_hi = nullptr,
    double mobility_sigma = 0.0,                // standard deviation of the mobility of a candidate
    double mobility_slice = 0.0,                // width of the slices of the window that are searched one by one
    const CandidateGate* gate = nullptr         // without one every candidate stays
) {
    const int64_t n_win_scans = sd.n_win_scans;
    if (n_win_scans < 3 || n_prec <= 0 || top_p <= 0) return {};
    constexpr double PI = 3.14159265358979323846;
    constexpr int N_BINS = DiaStripCache::N_RHO_BINS;
    constexpr double BIN_W = DiaStripCache::RHO_BIN_W;

    const int32_t* win_scans = sd.win_scans.data();
    const MzInvertedIndex& ms2_idx = sd.ms2_idx;
    const std::vector<float>& win_rt = ms2_idx.scan_rt;
    const std::vector<float>& scan_rho = sd.scan_rho;
    const std::vector<double>& scan_tic = sd.scan_tic;
    const std::vector<uint8_t>& par = sd.par;
    const bool is_staggered = sd.is_staggered;
    const std::vector<int32_t>& opp_prev = sd.opp_prev;
    const std::vector<int32_t>& opp_next = sd.opp_next;
    const std::vector<float>& opp_wp = sd.opp_wp;
    const std::vector<float>& opp_wn = sd.opp_wn;
    const std::vector<int32_t>& win_to_ms1 = sd.win_to_ms1;
    const int64_t n_ms1 = ms1_idx.n_scans;
    const bool by_mobility = ms2_idx.has_mobility;
    const float slice_width = mobility_slice > 0.0 ? static_cast<float>(std::max(1e-3, mobility_slice)) : 10.0f;

    // Gaussian matched-filter kernel: sqrt-intensity trace has sigma_sq = sqrt(2) * sigma_lin
    const double sig = std::clamp(sigma_scans, 0.75, 25.0);
    const double sig_sq = sig * 1.4142135623730951;
    const int rad = std::clamp(static_cast<int>(std::ceil(2.2 * sig_sq)), 2, 48);
    const int half_w = std::clamp(static_cast<int>(std::ceil(2.2 * sig_sq)), 2, 32);
    std::vector<double> kern(static_cast<size_t>(2 * rad + 1));
    double ksum = 0.0;
    for (int d = -rad; d <= rad; ++d) {
        double v = std::exp(-0.5 * (static_cast<double>(d) / sig_sq) * (static_cast<double>(d) / sig_sq));
        kern[static_cast<size_t>(d + rad)] = v;
        ksum += v;
    }
    for (double& v : kern) v /= ksum;
    // Linear-intensity Gaussian weights for apex integration & sqrt-intensity weights for shape correlation
    std::vector<double> g_wt(static_cast<size_t>(2 * half_w + 1));
    std::vector<double> g_wt_sq(static_cast<size_t>(2 * half_w + 1));
    for (int d = -half_w; d <= half_w; ++d) {
        g_wt[static_cast<size_t>(d + half_w)] = std::exp(-0.5 * (static_cast<double>(d) / sig) * (static_cast<double>(d) / sig));
        g_wt_sq[static_cast<size_t>(d + half_w)] = std::exp(-0.5 * (static_cast<double>(d) / sig_sq) * (static_cast<double>(d) / sig_sq));
    }

    const int32_t nws32 = static_cast<int32_t>(n_win_scans);
    const double ms1_tol_eff = std::max(2.0, ms1_tol_ppm);
    const double ms2_tol_eff = std::max(1.0, ms2_tol_ppm);
    const double ms2_sig_eff = std::max(1.0, ms2_sig_ppm);
    const double inv_ms2_sig = 1.0 / ms2_sig_eff;
    const int min_frag_base = std::max(2, min_frag_hits);
    const double mix_raw = std::clamp(raw_pick_mix, 0.0, 1.0);
    const int max_hits_per_prec = top_p;
    const int32_t nms_r = std::max(2, std::clamp(static_cast<int>(std::ceil(2.0 * sig)), 2, 24));     // scans between two peaks at least

#ifdef _OPENMP
    const int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#else
    (void)n_threads;
    constexpr int nt = 1;
#endif
    // Explicit outer page loop guarantees single writer per page and ascending in-page order
    // under every OpenMP runtime. Serial extraction forms one page moved directly to NNLS.
    const int64_t page_width = nt > 1 ? 64 : n_prec;
    const int64_t n_pages = 1 + (n_prec - 1) / page_width;
    std::vector<std::vector<DiaPeakHit>> pages(static_cast<size_t>(n_pages));
    const size_t max_rows = static_cast<size_t>(std::min<int64_t>(top_p, n_win_scans));
    const size_t tl_hint = std::min<size_t>(
        4096,
        (max_rows > 0 && static_cast<size_t>(page_width) <= 4096 / max_rows)
            ? static_cast<size_t>(page_width) * max_rows
            : 4096
    );
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if(nt > 1)
#endif
    {
        // Thread-local epoch-stamped scratch & reusable page buffer (zero wasted capacity on sparse pages!)
        std::vector<DiaPeakHit> page_rows;
        if (tl_hint > 0) {
            try { page_rows.reserve(tl_hint); } catch (const std::bad_alloc&) {}
        }
        std::vector<uint32_t> f_ep(static_cast<size_t>(n_win_scans), 0);
        std::vector<float>    f_bi(static_cast<size_t>(n_win_scans), 0.0f);
        std::vector<int32_t>  f_local(static_cast<size_t>(n_win_scans));
        uint32_t cur_fep = 1;

        std::vector<uint32_t> s_ep(static_cast<size_t>(n_win_scans), 0);
        std::vector<double>   s_raw_v(static_cast<size_t>(n_win_scans), 0.0);
        std::vector<double>   s_dem_v(static_cast<size_t>(n_win_scans), 0.0);
        std::vector<int32_t>  s_raw_c(static_cast<size_t>(n_win_scans), 0);
        std::vector<double>   s_raw_lf(static_cast<size_t>(n_win_scans), 0.0);
        std::vector<double>   s_dem_lf(static_cast<size_t>(n_win_scans), 0.0);
        std::vector<int32_t>  s_touched;
        s_touched.reserve(256);
        uint32_t cur_sep = 1;

        std::vector<uint64_t> sm_map((static_cast<size_t>(n_win_scans) + 63U) / 64U);
        std::vector<double>   sm_v(static_cast<size_t>(n_win_scans), 0.0);
        std::vector<int32_t>  sm_touched;
        sm_touched.reserve(512);

        // MS1 epoch-stamped dedup
        std::vector<uint32_t> m_ep(static_cast<size_t>(std::max<int64_t>(1, n_ms1)), 0);
        std::vector<int32_t>  m_hpos(static_cast<size_t>(std::max<int64_t>(1, n_ms1)), -1);
        uint32_t cur_mep = 1;

        std::vector<double> lib_w, lib_lin, core_w, core_lin;
        std::vector<int32_t> f_tot_cnt;
        std::vector<double> f_tot_int;
        std::vector<int32_t> hit_off;
        struct LocalHit { int32_t lt; float inten, ppm, mobility; };    // what a fragment left in one scan
        std::vector<LocalHit> all_hits;
        all_hits.reserve(1024);
        struct At { double ppm, mobility; };
        std::vector<At> f_at(static_cast<size_t>(n_win_scans));         // mass error and mobility there, times the signal
        std::vector<float> ms1_mob;                     // mobility of the precursor in the survey scans
        struct Near { float mobility; int32_t t; float signal, ppm; };
        std::vector<Near> gathered, by_step;            // the peaks at the m/z of every fragment, then by steps of half a slice
        std::vector<int32_t> gathered_off, step_off, step_next;
        struct Pick { double score; int32_t t, slice; };
        std::vector<Pick> picks;                        // the best candidates of a precursor over all slices of its mobility window
        std::vector<std::pair<double, double>> mob_of;  // mobility and weight of every fragment of a candidate

        // MS1 sparse hits for [M-1, M0, M+1, M+2]
        std::vector<dia_detail::SparseFragHit> ms1_hits[4];
        for (int k = 0; k < 4; ++k) ms1_hits[k].reserve(128);

        std::vector<std::pair<double, int32_t>> peaks;
        peaks.reserve(64);
        std::vector<int32_t> chosen;
        chosen.reserve(8);
        std::vector<double> tmp_vec, ppms, ratio_vec, log_ratio_vec;
        tmp_vec.reserve(16); ppms.reserve(16); ratio_vec.reserve(16); log_ratio_vec.reserve(16);

        // Local dense patch around each chosen apex (nf x W, W <= 65)
        std::vector<double> loc_raw, loc_dem, loc_ppm, loc_sq_raw, loc_sq_dem;
        std::vector<double> loc_c_dem, loc_c_raw, loc_c_p0, loc_c_p1;
        std::vector<double> loc_g, loc_g_sq, loc_tr_a, loc_tr_b, loc_other, loc_c_all_dem, loc_c_sec_dem;
        std::vector<double> f_area_raw, f_area_dem, f_area_p0, f_area_p1, f_coel_p;
        std::vector<double> loc_ms1[4], loc_ms1_ppm;
        std::vector<double> xby_mz;
        std::vector<uint8_t> xby_type; // 0=b, 1=y
        std::vector<int16_t> xby_num;
        std::vector<uint8_t> xby_is_lib;
        std::vector<int16_t> xby_lib_slot;
        xby_mz.reserve(64); xby_type.reserve(64); xby_num.reserve(64); xby_is_lib.reserve(64); xby_lib_slot.reserve(64);
        std::vector<int32_t> xby_count;     // peaks at the mass of every further ion while the precursor is looked for
        std::vector<int32_t> xby_hit_off;
        std::vector<int32_t> xby_hit_lt;
        std::vector<float> xby_hit_i, xby_hit_ppm;
        std::vector<double> loc_xby_tr, frag_cents;
        xby_count.reserve(64); xby_hit_off.reserve(65); xby_hit_lt.reserve(512); xby_hit_i.reserve(512); xby_hit_ppm.reserve(512);
        frag_cents.reserve(16);

        auto bump_fep = [&]() noexcept {
            if (++cur_fep == 0) { std::fill(f_ep.begin(), f_ep.end(), 0); cur_fep = 1; }
        };
        auto bump_sep = [&]() noexcept {
            if (++cur_sep == 0) { std::fill(s_ep.begin(), s_ep.end(), 0); cur_sep = 1; }
        };
        auto bump_mep = [&]() noexcept {
            if (++cur_mep == 0) { std::fill(m_ep.begin(), m_ep.end(), 0); cur_mep = 1; }
        };

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t page = 0; page < n_pages; ++page) {
            page_rows.clear();
            const int64_t pi_lo = page * page_width;
            const int64_t pi_hi = std::min(n_prec, pi_lo + page_width);
            for (int64_t pi = pi_lo; pi < pi_hi; ++pi) {
            const int64_t ai = direct_global_arrays ? static_cast<int64_t>(prec_global_idx[pi]) : pi;
            const int64_t fo = frag_offsets[ai];
            const int64_t fe = frag_offsets[ai + 1];
            const int64_t nf = fe - fo;
            if (nf < 2) continue;

            const float r0 = rt_lo[ai];
            const float r1 = rt_hi[ai];
            if (r0 > r1) continue;
            const int32_t t0 = static_cast<int32_t>(std::lower_bound(win_rt.begin(), win_rt.end(), r0) - win_rt.begin());
            const int32_t t1 = static_cast<int32_t>(std::upper_bound(win_rt.begin(), win_rt.end(), r1) - win_rt.begin());
            const int32_t T = t1 - t0;
            if (T < 3) continue;
            const int32_t t0_pad = std::max<int32_t>(0, t0 - 2);
            const int32_t t1_pad = std::min<int32_t>(nws32, t1 + 2);

            // Normalize library intensities: full (0..nf-1) and high-SNR core (0..nf_core-1, top-6)
            const int64_t nf_core = std::min<int64_t>(nf, 6);
            lib_w.resize(static_cast<size_t>(nf));
            lib_lin.resize(static_cast<size_t>(nf));
            core_w.resize(static_cast<size_t>(nf_core));
            core_lin.resize(static_cast<size_t>(nf_core));
            double lw_sq = 0.0, ll_sum = 0.0, cw_sq = 0.0, cl_sum = 0.0;
            for (int64_t f = 0; f < nf; ++f) {
                double lv = std::max(0.0, static_cast<double>(frag_int[fo + f]));
                lib_lin[static_cast<size_t>(f)] = lv;
                ll_sum += lv;
                double w = std::sqrt(lv);
                lib_w[static_cast<size_t>(f)] = w;
                lw_sq += w * w;
                if (f < nf_core) {
                    core_lin[static_cast<size_t>(f)] = lv;
                    cl_sum += lv;
                    core_w[static_cast<size_t>(f)] = w;
                    cw_sq += w * w;
                }
            }
            if (lw_sq <= 0.0 || ll_sum <= 0.0 || cw_sq <= 0.0 || cl_sum <= 0.0) continue;
            const double inv_lw = 1.0 / std::sqrt(lw_sq);
            const double inv_ll = 1.0 / ll_sum;
            for (int64_t f = 0; f < nf; ++f) {
                lib_w[static_cast<size_t>(f)] *= inv_lw;
                lib_lin[static_cast<size_t>(f)] *= inv_ll;
            }
            const double inv_cw = 1.0 / std::sqrt(cw_sq);
            const double inv_cl = 1.0 / cl_sum;
            for (int64_t f = 0; f < nf_core; ++f) {
                core_w[static_cast<size_t>(f)] *= inv_cw;
                core_lin[static_cast<size_t>(f)] *= inv_cl;
            }

            // In a run with mobilities, a precursor is looked for in slices of its mobility window, as wide as the ions of one species and half
            // overlapping: once to pick its best candidates over all slices, and once more where they are, to score them.
            const size_t first_row = page_rows.size();
            int slices = 1;
            size_t steps = 2;
            float mob0 = 0.0f, mob1 = 0.0f, slice_from = 0.0f;
            if (by_mobility) {
                const float from = mobility_lo != nullptr ? std::max(mobility_lo[ai], sd.mobility_lo) : sd.mobility_lo, to = mobility_hi != nullptr ? std::min(mobility_hi[ai], sd.mobility_hi) : sd.mobility_hi;
                const float step = 0.5f * slice_width;
                if (!(from <= to)) continue;
                steps = static_cast<size_t>(std::max(2, static_cast<int>(std::ceil((to - from) / step))));
                slices = static_cast<int>(steps) - 1;
                slice_from = std::min(from, 0.5f * (from + to - slice_width));
                const auto step_of = [&](const Near& q) noexcept { return std::min(steps - 1, static_cast<size_t>(std::max(0.0f, (q.mobility - slice_from) / step))); };
                gathered.clear();
                gathered_off.assign(1, 0);
                step_off.assign(static_cast<size_t>(nf) * (steps + 1), 0);
                for (int64_t f = 0; f < nf; ++f) {
                    const double tmz = frag_mz[fo + f] * (1.0 + ms2_shift_ppm * 1e-6), tol = std::max(0.0015, tmz * ms2_tol_ppm * 1e-6), to_ppm = 1e6 / tmz;
                    int32_t* count = step_off.data() + static_cast<size_t>(f) * (steps + 1);
                    ms2_idx.visit(tmz - tol, tmz + tol, t0_pad, t1_pad, [&](const MzInvertedIndex::Peak& q, double mz) {
                        if (q.mobility < from || q.mobility > to) return;
                        gathered.push_back({q.mobility, q.t, q.signal, static_cast<float>((mz - tmz) * to_ppm)});
                        ++count[step_of(gathered.back()) + 1];
                    });
                    gathered_off.push_back(static_cast<int32_t>(gathered.size()));
                }
                if (gathered.empty()) continue;
                by_step.resize(gathered.size());
                for (int64_t f = 0; f < nf; ++f) {
                    int32_t* off = step_off.data() + static_cast<size_t>(f) * (steps + 1);
                    off[0] = gathered_off[static_cast<size_t>(f)];
                    for (size_t k = 1; k <= steps; ++k) off[k] += off[k - 1];
                    step_next.assign(off, off + steps);
                    for (int32_t q = gathered_off[static_cast<size_t>(f)]; q < gathered_off[static_cast<size_t>(f) + 1]; ++q) by_step[static_cast<size_t>(step_next[step_of(gathered[static_cast<size_t>(q)])]++)] = gathered[static_cast<size_t>(q)];
                }
            }
            picks.clear();
            for (int step = slices > 1 ? -slices : 0; step < slices; ++step) {
            const int slice = step < 0 ? step + slices : step;
            if (step == 0 && slices > 1) {
                std::sort(picks.begin(), picks.end(), [](const Pick& a, const Pick& b) { return a.score != b.score ? a.score > b.score : std::tie(a.slice, a.t) < std::tie(b.slice, b.t); });
                size_t kept = 0;
                for (size_t i = 0; i < picks.size() && static_cast<int>(kept) < max_hits_per_prec; ++i) {
                    const Pick p = picks[i];
                    if (std::none_of(picks.begin(), picks.begin() + static_cast<std::ptrdiff_t>(kept), [&](const Pick& k) { return std::abs(k.t - p.t) <= nms_r && std::abs(k.slice - p.slice) <= 1; })) picks[kept++] = p;
                }
                picks.resize(kept);
            }
            if (step >= 0 && slices > 1 && std::none_of(picks.begin(), picks.end(), [&](const Pick& k) { return k.slice == slice; })) continue;
            if (by_mobility) {
                mob0 = slice_from + 0.5f * slice_width * static_cast<float>(slice);
                mob1 = mob0 + slice_width;
            }
            const double mob_share = by_mobility ? sd.share_between(mob0, mob1) : 1.0;

            // Query inverted MS2 index for each fragment (O(1) + O(k_hits))
            f_tot_cnt.assign(static_cast<size_t>(nf), 0);
            f_tot_int.assign(static_cast<size_t>(nf), 0.0);
            hit_off.resize(static_cast<size_t>(nf + 1));
            all_hits.clear();
            bump_sep();
            s_touched.clear();
            int n_frags_in_win = 0;
            int n_raw_hit2 = 0;
            const double inv_nf_core = 1.0 / static_cast<double>(nf_core);
            const int min_frag_req = static_cast<int>(std::min<int64_t>(nf, min_frag_base));

            for (int64_t f = 0; f < nf; ++f) {
                if (n_frags_in_win + static_cast<int>(nf - f) < min_frag_req) break;
                hit_off[static_cast<size_t>(f)] = static_cast<int32_t>(all_hits.size());
                const double tmz = frag_mz[fo + f] * (1.0 + ms2_shift_ppm * 1e-6);
                const double tol = std::max(0.0015, tmz * ms2_tol_ppm * 1e-6);
                const double to_ppm = 1e6 / tmz;
                bump_fep();
                int32_t local = 0;                      // scans with a signal
                double isum = 0.0;
                const auto see = [&](int32_t t, float signal, float ppm, float mobility) {
                    if (!(signal > 0.0f) || !std::isfinite(signal) || !std::isfinite(ppm)) return;
                    const size_t at = static_cast<size_t>(t);
                    if (f_ep[at] != cur_fep) {
                        f_ep[at] = cur_fep;
                        f_bi[at] = 0.0f;
                        f_at[at] = {0.0, 0.0};
                        f_local[static_cast<size_t>(local++)] = t;
                    } else if (!by_mobility) {          // the strongest centroid of a scan counts; of a slice of the mobility all, which are of one ion species
                        if (signal <= f_bi[at]) return;
                        isum -= static_cast<double>(f_bi[at]);
                        f_bi[at] = 0.0f;
                        f_at[at] = {0.0, 0.0};
                    }
                    isum += static_cast<double>(signal);
                    f_bi[at] += signal;
                    if (!by_mobility) {
                        f_at[at].ppm = static_cast<double>(ppm);
                        f_at[at].mobility = static_cast<double>(mobility);
                    } else {
                        f_at[at].ppm += static_cast<double>(signal) * static_cast<double>(ppm);
                        f_at[at].mobility += static_cast<double>(signal) * static_cast<double>(mobility);
                    }
                };
                if (by_mobility) {
                    const int32_t* off = step_off.data() + static_cast<size_t>(f) * (steps + 1) + static_cast<size_t>(slice);
                    for (int32_t p = off[0]; p < off[2]; ++p) {
                        const Near& q = by_step[static_cast<size_t>(p)];
                        see(q.t, q.signal, q.ppm, q.mobility);
                    }
                } else {
                    ms2_idx.visit(tmz - tol, tmz + tol, t0_pad, t1_pad, [&](const MzInvertedIndex::Peak& q, double mz) { see(q.t, q.signal, static_cast<float>((mz - tmz) * to_ppm), 0.0f); });
                }
                f_tot_cnt[static_cast<size_t>(f)] = local;
                f_tot_int[static_cast<size_t>(f)] = isum;
                if (!local) continue;
                ++n_frags_in_win;

                // Accumulate IDF- & background-normalized composite raw & staggered-demux traces in [t0, t1)
                // Scale-invariant (y / bg_f) so a single ubiquitous high-intensity interferer cannot drown low-abundance peptides.
                const double bg_f = std::max(1.0, isum / static_cast<double>(t1_pad - t0_pad));
                const double p_occ_f = std::clamp((static_cast<double>(local) + 0.5) / (static_cast<double>(t1_pad - t0_pad) + 1.0), 1e-6, 0.999999);
                const double wf = lib_w[static_cast<size_t>(f)] * (-std::log(p_occ_f)) / std::sqrt(bg_f);
                const double lf_p = lib_lin[static_cast<size_t>(f)];
                for (int32_t hi = 0; hi < local; ++hi) {
                    const int32_t lt = f_local[static_cast<size_t>(hi)];
                    const float value = f_bi[static_cast<size_t>(lt)];
                    if (!(value > 0.0f)) continue;
                    const float avg_ppm = by_mobility ? static_cast<float>(f_at[static_cast<size_t>(lt)].ppm / static_cast<double>(value)) : static_cast<float>(f_at[static_cast<size_t>(lt)].ppm);
                    const float avg_mob = by_mobility ? static_cast<float>(f_at[static_cast<size_t>(lt)].mobility / static_cast<double>(value)) : static_cast<float>(f_at[static_cast<size_t>(lt)].mobility);
                    all_hits.push_back({lt, value, avg_ppm, avg_mob});
                    if (lt < t0 || lt >= t1) continue;
                    const double y_obs = static_cast<double>(value);
                    if (y_obs <= 0.0) continue;
                    double y_dem = y_obs;
                    if (is_staggered) {
                        const size_t ltu = static_cast<size_t>(lt);
                        double y_opp = 0.0;
                        int32_t ip = opp_prev[ltu];
                        if (ip >= 0 && f_ep[static_cast<size_t>(ip)] == cur_fep) {
                            y_opp += static_cast<double>(opp_wp[ltu]) * static_cast<double>(f_bi[static_cast<size_t>(ip)]);
                        }
                        int32_t in = opp_next[ltu];
                        if (in >= 0 && f_ep[static_cast<size_t>(in)] == cur_fep) {
                            y_opp += static_cast<double>(opp_wn[ltu]) * static_cast<double>(f_bi[static_cast<size_t>(in)]);
                        }
                        y_dem = std::min(y_obs, y_opp);
                    }
                    const size_t ltu = static_cast<size_t>(lt);
                    if (s_ep[ltu] != cur_sep) {
                        s_ep[ltu] = cur_sep;
                        s_raw_v[ltu] = wf * std::sqrt(y_obs);
                        s_raw_c[ltu] = 1;
                        s_raw_lf[ltu] = lf_p;
                        if (is_staggered) {
                            s_dem_v[ltu] = y_dem > 0.0 ? wf * std::sqrt(y_dem) : 0.0;
                            s_dem_lf[ltu] = y_dem > 0.0 ? lf_p : 0.0;
                        }
                        s_touched.push_back(lt);
                    } else {
                        s_raw_v[ltu] += wf * std::sqrt(y_obs);
                        if (++s_raw_c[ltu] == 2) ++n_raw_hit2;
                        s_raw_lf[ltu] += lf_p;
                        if (is_staggered && y_dem > 0.0) {
                            s_dem_v[ltu] += wf * std::sqrt(y_dem);
                            s_dem_lf[ltu] += lf_p;
                        }
                    }
                }
            }
            hit_off[static_cast<size_t>(nf)] = static_cast<int32_t>(all_hits.size());
            if (n_frags_in_win < min_frag_req || n_raw_hit2 == 0) continue;

            // Sparse Gaussian matched-filter smoothing on touched scans (intensity-fraction weighted)
            std::fill(sm_v.begin() + t0, sm_v.begin() + t1, 0.);
            std::fill(sm_map.begin() + (t0 >> 6), sm_map.begin() + ((t1 - 1) >> 6) + 1, uint64_t{0});
            sm_touched.clear();
            for (int32_t lt : s_touched) {
                const size_t ltu = static_cast<size_t>(lt);
                double cr = s_raw_v[ltu] * s_raw_lf[ltu];
                double cp = cr;
                if (is_staggered) {
                    double cd = s_dem_v[ltu] * s_dem_lf[ltu];
                    cp = (1.0 - mix_raw) * cd + mix_raw * cr;
                }
                if (cp <= 0.0) continue;
                int32_t u_lo = std::max(t0, lt - rad);
                int32_t u_hi = std::min(t1 - 1, lt + rad);
                // Add in the same order at every scan. Only the coverage
                // bookkeeping is separate, so the contiguous multiply-adds
                // are independent and a compiler may vectorize them.
                double* dest = sm_v.data() + u_lo;
                const double* weight = kern.data() + (u_lo - lt + rad);
                for (int32_t j = 0; j <= u_hi - u_lo; ++j) dest[j] += cp * weight[j];
                // Iterate set bits of first-time coverage, in scan order
                // within this interval, preserving the final reduction order.
                const int32_t a = u_lo >> 6, b = u_hi >> 6;
                for (int32_t p = a; p <= b; ++p) {
                    auto& seen = sm_map[static_cast<size_t>(p)];
                    if (seen == ~uint64_t{0}) continue;
                    const uint64_t mask = (~uint64_t{0} << (p == a ? (u_lo & 63) : 0))
                                        & (~uint64_t{0} >> (p == b ? 63 - (u_hi & 63) : 0));
                    uint64_t fresh = mask & ~seen;
                    seen |= mask;
                    while (fresh) {
                        sm_touched.push_back((p << 6) + std::countr_zero(fresh));
                        fresh &= fresh - 1;
                    }
                }
            }
            if (sm_touched.empty()) continue;

            // Compute exact sum & local maxima over sm_touched
            auto get_sm = [&](int32_t u) noexcept -> double {
                return sm_v[static_cast<size_t>(u)];
            };
            double sum_sm = 0.0;
            peaks.clear();
            const bool use_rt_pick = (prec_pred_rt != nullptr && rt_sigma > 0.0);
            const double prt_pick = use_rt_pick ? static_cast<double>(prec_pred_rt[ai]) : 0.0;
            const double inv_rts_pick = use_rt_pick ? (1.0 / rt_sigma) : 0.0;
            for (int32_t u : sm_touched) {
                double v = sm_v[static_cast<size_t>(u)];
                sum_sm += v;
                if (u > t0 && u + 1 < t1 && v > 0.0 && v >= get_sm(u - 1) && v >= get_sm(u + 1)) {
                    double pv = v;
                    if (use_rt_pick) {
                        double rz = (static_cast<double>(win_rt[static_cast<size_t>(u)]) - prt_pick) * inv_rts_pick;
                        pv /= (1.0 + 0.25 * rz * rz);
                    }
                    peaks.emplace_back(pv, u);
                }
            }
            if (peaks.empty()) continue;
            std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });

            // Non-maximum suppression of radius max(2, ceil(2 * sig_lin))
            chosen.clear();
            double top_sm0 = get_sm(peaks[0].second);
            double top_sm1 = 0.0;
            for (const auto& kv : peaks) {
                int32_t tc = kv.second;
                bool clash = false;
                for (int32_t prev : chosen) {
                    if (std::abs(tc - prev) <= nms_r) { clash = true; break; }
                }
                if (!clash) {
                    if (chosen.size() == 1) top_sm1 = get_sm(tc);
                    chosen.push_back(tc);
                    if (static_cast<int>(chosen.size()) >= std::max(max_hits_per_prec, 2)) break;
                }
            }
            size_t n_raw_cand = std::min(chosen.size(), static_cast<size_t>(max_hits_per_prec));
            if (n_raw_cand == 0) continue;
            // Quick exact pre-filter on apex +- 1 matched fragment count before querying MS1 & extra b/y ions
            uint8_t cand_keep[16] = {};
            int n_any_keep = 0;
            for (size_t pk_i = 0; pk_i < n_raw_cand && pk_i < 16; ++pk_i) {
                int32_t tc = chosen[pk_i];
                int c_sum = (s_ep[static_cast<size_t>(tc)] == cur_sep ? s_raw_c[static_cast<size_t>(tc)] : 0)
                          + (tc > 0 && s_ep[static_cast<size_t>(tc - 1)] == cur_sep ? s_raw_c[static_cast<size_t>(tc - 1)] : 0)
                          + (tc + 1 < nws32 && s_ep[static_cast<size_t>(tc + 1)] == cur_sep ? s_raw_c[static_cast<size_t>(tc + 1)] : 0);
                if (c_sum < min_frag_req) continue;
                int n_hit = 0;
                for (int64_t f = 0; f < nf; ++f) {
                    int32_t h0 = hit_off[static_cast<size_t>(f)];
                    int32_t h1 = hit_off[static_cast<size_t>(f + 1)];
                    for (int32_t hi = h0; hi < h1; ++hi) {
                        if (std::abs(all_hits[static_cast<size_t>(hi)].lt - tc) <= 1 && all_hits[static_cast<size_t>(hi)].inten > 0.0f) {
                            ++n_hit;
                            break;
                        }
                    }
                    if (n_hit >= min_frag_req) break;
                }
                if (n_hit < min_frag_req) continue;
                if (step < 0) {
                    picks.push_back({std::find_if(peaks.begin(), peaks.end(), [&](const auto& kv) { return kv.second == tc; })->first, tc, slice});
                } else if (slices == 1 || std::any_of(picks.begin(), picks.end(), [&](const Pick& k) { return k.slice == slice && k.t == tc; })) {
                    cand_keep[pk_i] = 1; ++n_any_keep;
                }
            }
            if (n_any_keep == 0) continue;
            const size_t n_score_peaks = n_raw_cand;

            // The survey scans (M-1, M0, M+1, M+2) and the further b and y ions of a precursor are looked up once, when the first of its
            // candidates needs them.
            const double pmz = prec_mz[ai];
            const int32_t pz = prec_charge[ai];
            const double p_neutral = (pmz - MASS_PROTON) * static_cast<double>(pz);
            const auto theo_iso = averagine_envelope3(p_neutral);
            double ms1_m0_tot_int = 0.0;
            const bool do_ms1 = (n_ms1 > 0 && pz > 0 && pmz > 0.0);
            int32_t n_ms1_seen = static_cast<int32_t>(n_ms1);
            const auto look_up_survey = [&]() {
                if (!do_ms1) return;
                const double corr_pmz = pmz * (1.0 + ms1_shift_ppm * 1e-6);
                const double iso_step = MASS_C13_DIFF / static_cast<double>(pz);
                const int32_t mt0 = std::max<int32_t>(0, win_to_ms1[static_cast<size_t>(t0)] - 2);
                const int32_t mt1 = std::min<int32_t>(static_cast<int32_t>(n_ms1), win_to_ms1[static_cast<size_t>(t1 - 1)] + 3);
                n_ms1_seen = mt1 - mt0;
                for (int k = 0; k < 4; ++k) {
                    ms1_hits[k].clear();
                    if (k == 1) ms1_mob.clear();
                    double tmz = corr_pmz + static_cast<double>(k - 1) * iso_step;
                    if (tmz <= 0.0) continue;
                    double mtol = std::max(0.002, tmz * ms1_tol_eff * 1e-6);
                    const double inv_ppm = 1e6 / tmz;
                    bump_mep();
                    ms1_idx.visit(tmz - mtol, tmz + mtol, mt0, mt1, [&](const MzInvertedIndex::Peak& q, double mz) {
                        if (!(q.signal > 0.0f) || !std::isfinite(q.signal)) return;
                        if (by_mobility && (!std::isfinite(q.mobility) || q.mobility < mob0 || q.mobility > mob1)) return;
                        const size_t ltu = static_cast<size_t>(q.t);
                        const float ppm = static_cast<float>((mz - tmz) * inv_ppm);
                        if (m_ep[ltu] != cur_mep) {
                            m_ep[ltu] = cur_mep;
                            m_hpos[ltu] = static_cast<int32_t>(ms1_hits[k].size());
                            ms1_hits[k].push_back({q.t, q.signal, ppm});
                            if (k == 1) { ms1_mob.push_back(q.mobility); ms1_m0_tot_int += static_cast<double>(q.signal); }
                            return;
                        }
                        const size_t hp = static_cast<size_t>(m_hpos[ltu]);
                        dia_detail::SparseFragHit& h = ms1_hits[k][hp];
                        if (by_mobility) {
                            const double new_i = static_cast<double>(h.inten) + static_cast<double>(q.signal);
                            h.inten = static_cast<float>(new_i);
                            const double w = new_i > 0.0 ? static_cast<double>(q.signal) / new_i : 0.0;
                            h.ppm = static_cast<float>(static_cast<double>(h.ppm) + w * (static_cast<double>(ppm) - static_cast<double>(h.ppm)));
                            if (k == 1) { ms1_mob[hp] = static_cast<float>(static_cast<double>(ms1_mob[hp]) + w * (static_cast<double>(q.mobility) - static_cast<double>(ms1_mob[hp]))); ms1_m0_tot_int += static_cast<double>(q.signal); }
                        } else if (q.signal > h.inten) {
                            if (k == 1) ms1_m0_tot_int += static_cast<double>(q.signal - h.inten);
                            h.inten = q.signal;
                            h.ppm = ppm;
                        }
                    });
                }
            };

            const bool do_xby = (seq_buf != nullptr && seq_off != nullptr && use_xby != nullptr && use_xby[ai] != 0);
            int32_t xby_seq_len = 0;
            int32_t xby_n_extra_theo = 0;
            const auto look_up_series = [&]() {
                if (!do_xby) return;
                const int32_t gpi = prec_global_idx[pi];
                const char* sptr = seq_buf + seq_off[gpi];
                const size_t L = static_cast<size_t>(seq_off[gpi + 1] - seq_off[gpi]);
                xby_seq_len = static_cast<int32_t>(L);
                xby_mz.clear(); xby_type.clear(); xby_num.clear(); xby_is_lib.clear(); xby_lib_slot.clear();
                xby_hit_off.clear(); xby_hit_lt.clear(); xby_hit_i.clear(); xby_hit_ppm.clear();
                xby_count.clear();
                if (L >= 5 && L <= 64) {
                    const auto& aa = aa_mass_table(true);
                    double pref[64];
                    double acc = 0.0;
                    bool aa_ok = true;
                    for (size_t j = 0; j < L; ++j) {
                        unsigned char c = static_cast<unsigned char>(sptr[j]);
                        if (c >= 128 || aa[c] < 0.0) { aa_ok = false; break; }
                        acc += aa[c];
                        pref[j] = acc;
                    }
                    if (aa_ok) {
                        const int max_fz = (pz >= 3) ? 2 : 1;
                        int32_t c_lo = nws32, c_hi = -1;
                        int32_t kept_tc[16];
                        int n_kept_tc = 0;
                        for (size_t k = 0; k < n_score_peaks; ++k) {
                            if (k < 16 && !cand_keep[k]) continue;
                            if (chosen[k] < c_lo) c_lo = chosen[k];
                            if (chosen[k] > c_hi) c_hi = chosen[k];
                            if (n_kept_tc < 16) kept_tc[n_kept_tc++] = chosen[k];
                        }
                        if (c_hi < 0) { c_lo = chosen[0]; c_hi = chosen[0]; }
                        c_lo = std::max<int32_t>(0, c_lo - half_w);
                        c_hi = std::min<int32_t>(nws32 - 1, c_hi + half_w);
                        auto add_ion = [&](double imz, uint8_t itype, int16_t inum) {
                            if (imz < 200.0 || imz > 1800.0) return;
                            bool in_lib = false;
                            int16_t exact_slot = -1;
                            for (int64_t f = 0; f < nf; ++f) {
                                double dm = std::abs(frag_mz[fo + f] - imz);
                                if (dm <= 0.02) {
                                    in_lib = true;
                                    if (dm <= 1e-4 && f < 64) exact_slot = static_cast<int16_t>(f);
                                    break;
                                }
                            }
                            if (!in_lib) ++xby_n_extra_theo;
                            xby_mz.push_back(imz);
                            xby_type.push_back(itype);
                            xby_num.push_back(inum);
                            xby_is_lib.push_back(in_lib ? 1 : 0);
                            xby_lib_slot.push_back(exact_slot);
                            xby_hit_off.push_back(static_cast<int32_t>(xby_hit_lt.size()));
                            if (exact_slot >= 0) {
                                xby_count.push_back(0);
                                return;
                            }
                            const double tmz = imz * (1.0 + ms2_shift_ppm * 1e-6);
                            const double tol = std::max(0.0015, tmz * ms2_tol_ppm * 1e-6);
                            const double inv_ppm = 1e6 / tmz;
                            int32_t cnt = 0;
                            ms2_idx.visit(tmz - tol, tmz + tol, t0_pad, t1_pad, [&](const MzInvertedIndex::Peak& q, double mz) {
                                if (by_mobility && (q.mobility < mob0 || q.mobility > mob1)) return;
                                ++cnt;
                                if (q.t < c_lo || q.t > c_hi) return;
                                for (int kk = 0; kk < n_kept_tc; ++kk) {
                                    if (std::abs(q.t - kept_tc[kk]) > half_w) continue;
                                    xby_hit_lt.push_back(q.t);
                                    xby_hit_i.push_back(q.signal);
                                    xby_hit_ppm.push_back(static_cast<float>((mz - tmz) * inv_ppm));
                                    break;
                                }
                            });
                            xby_count.push_back(cnt);
                        };
                        for (int fz = 1; fz <= max_fz; ++fz) {
                            double inv_fz = 1.0 / static_cast<double>(fz);
                            for (size_t cut = 1; cut + 1 < L; ++cut) {
                                add_ion((pref[cut] + fz * MASS_PROTON) * inv_fz, 0, static_cast<int16_t>(cut + 1));
                                double ym = (acc - pref[L - 2 - cut]) + MASS_H2O;
                                add_ion((ym + fz * MASS_PROTON) * inv_fz, 1, static_cast<int16_t>(cut + 1));
                            }
                        }
                        xby_hit_off.push_back(static_cast<int32_t>(xby_hit_lt.size()));
                    }
                }
            };

            // Score each chosen apex using a tiny local dense patch [w0_pad, w1_pad), in three looks: the spectrum, the traces of its
            // fragments, then survey scans and further ions. A gate may end it after each.
            // Note: page_rows is shared across this page (up to 64 precursors); only push_back.
            bool looked_up = false;
            for (size_t pk_i = 0; pk_i < n_score_peaks; ++pk_i) {
                if (pk_i < 16 && !cand_keep[pk_i]) continue;
                const int32_t tc = chosen[pk_i];
                const int32_t w0 = std::max(t0, tc - half_w);
                const int32_t w1 = std::min(t1, tc + half_w + 1);
                const int32_t W = w1 - w0;
                if (W < 3) continue;
                const int32_t w0p = std::max(t0_pad, w0 - 2);
                const int32_t w1p = std::min(t1_pad, w1 + 2);
                const int32_t Wp = w1p - w0p;
                const int32_t ex0 = std::max<int32_t>(0, tc - 2 * half_w);
                const int32_t ex1 = std::min<int32_t>(nws32, tc + 2 * half_w + 1);
                const int32_t n_out_scans = std::max<int32_t>(1, t1_pad - t0_pad - (std::min(ex1, t1_pad) - std::max(ex0, t0_pad)));

                // Linearly interpolated FWHM on smoothed sqrt-intensity trace around tc
                const double sm_tc = get_sm(tc);
                const double half_val = 0.5 * sm_tc;
                int32_t wl = tc, wr = tc;
                while (wl > t0 && get_sm(wl) > half_val) --wl;
                while (wr + 1 < t1 && get_sm(wr) > half_val) ++wr;
                double xl = static_cast<double>(wl);
                if (wl < tc) {
                    double v0 = get_sm(wl), v1 = get_sm(wl + 1);
                    if (v1 > v0) xl += std::clamp((half_val - v0) / (v1 - v0), 0.0, 1.0);
                }
                double xr = static_cast<double>(wr);
                if (wr > tc) {
                    double v0 = get_sm(wr - 1), v1 = get_sm(wr);
                    if (v0 > v1) xr -= std::clamp((half_val - v1) / (v0 - v1), 0.0, 1.0);
                }
                const float fwhm = static_cast<float>(std::max(0.5, xr - xl));

                // Out-of-apex background scale of sm
                double in_sm = 0.0;
                for (int32_t u = w0; u < w1; ++u) in_sm += get_sm(u);
                const double bg_mean_sm = std::max(0.0, sum_sm - in_sm) / static_cast<double>(std::max<int32_t>(1, T - W));
                const double snr = std::log1p(sm_tc / std::max(bg_mean_sm, 1e-3));
                const double delta_sm = (pk_i == 0)
                    ? std::log1p(sm_tc / std::max(top_sm1, std::max(bg_mean_sm, 1e-3)))
                    : -std::log1p(top_sm0 / std::max(sm_tc, std::max(bg_mean_sm, 1e-3)));

                // Gaussian weights on [w0, w1) and parity-specific weight sums
                loc_g.resize(static_cast<size_t>(W));
                loc_g_sq.resize(static_cast<size_t>(W));
                double gsum_tot = 0.0, gsum_p0 = 0.0, gsum_p1 = 0.0;
                for (int32_t j = 0; j < W; ++j) {
                    int32_t u = w0 + j;
                    double gv = g_wt[static_cast<size_t>(u - tc + half_w)];
                    loc_g[static_cast<size_t>(j)] = gv;
                    loc_g_sq[static_cast<size_t>(j)] = g_wt_sq[static_cast<size_t>(u - tc + half_w)];
                    gsum_tot += gv;
                    if (par[static_cast<size_t>(u)] == 0) gsum_p0 += gv; else gsum_p1 += gv;
                }
                const double inv_gp0 = (gsum_p0 > 1e-12) ? (1.0 / gsum_p0) : 0.0;
                const double inv_gp1 = (gsum_p1 > 1e-12) ? (1.0 / gsum_p1) : 0.0;

                // Fill tiny dense patch [nf x W] for raw, demux, ppm
                loc_raw.assign(static_cast<size_t>(nf * W), 0.0);
                loc_dem.assign(static_cast<size_t>(nf * W), 0.0);
                loc_sq_raw.assign(static_cast<size_t>(nf * W), 0.0);
                loc_sq_dem.assign(static_cast<size_t>(nf * W), 0.0);
                loc_ppm.assign(static_cast<size_t>(nf * W), 0.0);
                uint8_t f_apex_hit[64] = {};
                f_area_raw.assign(static_cast<size_t>(nf), 0.0);
                f_area_dem.assign(static_cast<size_t>(nf), 0.0);
                f_area_p0.assign(static_cast<size_t>(nf), 0.0);
                f_area_p1.assign(static_cast<size_t>(nf), 0.0);
                loc_c_dem.assign(static_cast<size_t>(W), 0.0);
                loc_c_raw.assign(static_cast<size_t>(W), 0.0);
                loc_c_all_dem.assign(static_cast<size_t>(W), 0.0);
                loc_c_sec_dem.assign(static_cast<size_t>(W), 0.0);
                loc_c_p0.assign(static_cast<size_t>(W), 0.0);
                loc_c_p1.assign(static_cast<size_t>(W), 0.0);

                // Tiny padded buffer for opposite-parity lookup of one fragment at a time
                double pad_i[80];
                int n_matched_raw = 0, n_demux = 0, n_apex_both = 0, n_top3_dem = 0;
                int all_n_matched_raw = 0, all_n_demux = 0, sec_n_demux = 0, sec_n_both = 0;
                double matched_lfrac_raw = 0.0, matched_lfrac_dem = 0.0, all_mfrac_dem = 0.0;
                double pll = 0.0, idf_raw = 0.0, idf_dem = 0.0, idf_w = 0.0;
                double all_idf_dem = 0.0, all_idf_w = 0.0, sec_idf_dem = 0.0, sec_idf_w = 0.0;
                double bg_snr_sum = 0.0, all_bg_snr_sum = 0.0;
                double rms_sum = 0.0, w_abs_ppm_sum = 0.0, w_abs_ppm_den = 0.0;
                double all_wppm_sum = 0.0, all_wppm_den = 0.0, sec_wppm_sum = 0.0, sec_wppm_den = 0.0;
                double mass_ll_c = 0.0, mass_ll_a = 0.0, tight_frac_c = 0.0;
                double ppm_tstd_num = 0.0, ppm_tstd_den = 0.0;
                int strongest_dem_f = -1;
                double strongest_dem_a = 0.0;
                ppms.clear();
                ratio_vec.clear();
                log_ratio_vec.clear();
                const float* rho_row = scan_rho.data() + static_cast<size_t>(tc) * N_BINS;

                for (int64_t f = 0; f < nf; ++f) {
                    const bool is_core = (f < nf_core);
                    const int32_t h0 = hit_off[static_cast<size_t>(f)];
                    const int32_t h1 = hit_off[static_cast<size_t>(f + 1)];
                    const double tmz = frag_mz[fo + f] * (1.0 + ms2_shift_ppm * 1e-6);
                    int32_t in_ex_cnt = 0;
                    double in_ex_int = 0.0;
                    for (int32_t j = 0; j < Wp; ++j) pad_i[j] = 0.0;
                    for (int32_t hi = h0; hi < h1; ++hi) {
                        const auto& sh = all_hits[static_cast<size_t>(hi)];
                        if (sh.lt >= ex0 && sh.lt < ex1) {
                            ++in_ex_cnt;
                            in_ex_int += static_cast<double>(sh.inten);
                        }
                        if (sh.lt >= w0p && sh.lt < w1p) {
                            pad_i[sh.lt - w0p] = static_cast<double>(sh.inten);
                            if (std::abs(sh.lt - tc) <= 3 && sh.lt >= w0 && sh.lt < w1) {     // no mass farther out is used
                                loc_ppm[static_cast<size_t>(f * W + (sh.lt - w0))] = static_cast<double>(sh.ppm);
                            }
                        }
                    }

                    double a_raw = 0.0, a_dem = 0.0, a_p0 = 0.0, a_p1 = 0.0;
                    double ppm_num = 0.0, ppm_den = 0.0;
                    bool apex_hit = false, apex_p0 = false, apex_p1 = false;
                    const double wf_all = lib_w[static_cast<size_t>(f)];
                    const double lf_all = lib_lin[static_cast<size_t>(f)];
                    const double wf_c = is_core ? core_w[static_cast<size_t>(f)] : 0.0;
                    const double lf_c = is_core ? core_lin[static_cast<size_t>(f)] : 0.0;
                    for (int32_t j = 0; j < W; ++j) {
                        int32_t u = w0 + j;
                        double gv = loc_g[static_cast<size_t>(j)];
                        double yo = pad_i[u - w0p];
                        double yd = yo;
                        if (is_staggered) {
                            double yopp = 0.0;
                            int32_t ip = opp_prev[static_cast<size_t>(u)];
                            if (ip >= w0p && ip < w1p) yopp += static_cast<double>(opp_wp[static_cast<size_t>(u)]) * pad_i[ip - w0p];
                            int32_t in = opp_next[static_cast<size_t>(u)];
                            if (in >= w0p && in < w1p) yopp += static_cast<double>(opp_wn[static_cast<size_t>(u)]) * pad_i[in - w0p];
                            yd = std::min(yo, yopp);
                            if (is_core) {
                                if (par[static_cast<size_t>(u)] == 0) {
                                    loc_c_p0[static_cast<size_t>(j)] += wf_c * std::sqrt(yo);
                                    loc_c_p1[static_cast<size_t>(j)] += wf_c * std::sqrt(yopp);
                                } else {
                                    loc_c_p1[static_cast<size_t>(j)] += wf_c * std::sqrt(yo);
                                    loc_c_p0[static_cast<size_t>(j)] += wf_c * std::sqrt(yopp);
                                }
                            }
                        }
                        const double sqo = (yo > 0.0) ? std::sqrt(yo) : 0.0;
                        const double sqd = (yd > 0.0) ? ((yd == yo) ? sqo : std::sqrt(yd)) : 0.0;
                        loc_raw[static_cast<size_t>(f * W + j)] = yo;
                        loc_dem[static_cast<size_t>(f * W + j)] = yd;
                        loc_sq_raw[static_cast<size_t>(f * W + j)] = sqo;
                        loc_sq_dem[static_cast<size_t>(f * W + j)] = sqd;
                        a_raw += gv * yo;
                        a_dem += gv * yd;
                        if (par[static_cast<size_t>(u)] == 0) a_p0 += gv * yo; else a_p1 += gv * yo;
                        if (yo > 0.0) {
                            if (is_core) loc_c_raw[static_cast<size_t>(j)] += wf_c * sqo;
                            int32_t dt = std::abs(u - tc);
                            if (dt <= 1) apex_hit = true;
                            if (dt <= 2) {
                                if (par[static_cast<size_t>(u)] == 0) apex_p0 = true; else apex_p1 = true;
                                double pw = gv * sqo;
                                ppm_num += pw * loc_ppm[static_cast<size_t>(f * W + j)];
                                ppm_den += pw;
                            }
                        }
                        if (yd > 0.0) {
                            loc_c_all_dem[static_cast<size_t>(j)] += wf_all * sqd;
                            if (is_core) loc_c_dem[static_cast<size_t>(j)] += wf_c * sqd;
                            else loc_c_sec_dem[static_cast<size_t>(j)] += wf_all * sqd;
                        }
                    }
                    double n_p0 = a_p0 * inv_gp0;
                    double n_p1 = a_p1 * inv_gp1;
                    f_area_raw[static_cast<size_t>(f)] = a_raw;
                    f_area_dem[static_cast<size_t>(f)] = a_dem;
                    f_area_p0[static_cast<size_t>(f)] = n_p0;
                    f_area_p1[static_cast<size_t>(f)] = n_p1;
                    bool both_hit = is_staggered ? (apex_p0 && apex_p1) : apex_hit;

                    const int32_t out_cnt = std::max<int32_t>(0, f_tot_cnt[static_cast<size_t>(f)] - in_ex_cnt);
                    const double out_int = std::max(0.0, f_tot_int[static_cast<size_t>(f)] - in_ex_int);
                    const double p_occ = std::clamp((static_cast<double>(out_cnt) + 0.5) / (static_cast<double>(n_out_scans) + 1.0), 1e-6, 0.999999);
                    const double bg_mean = out_int / static_cast<double>(n_out_scans);
                    const double info_occ = -std::log(p_occ);
                    const double miss_occ = 0.25 * std::log(1.0 - p_occ);
                    const double bsnr_f = (a_dem > 0.0) ? std::log1p((a_dem / std::max(gsum_tot, 1e-12)) / std::max(bg_mean, 1.0)) : 0.0;
                    const double abs_pe = (ppm_den > 0.0) ? std::abs(ppm_num / ppm_den) : -1.0;

                    if (apex_hit) { ++all_n_matched_raw; if (f < 64) f_apex_hit[f] = 1; }
                    if (a_dem > 0.0) {
                        ++all_n_demux;
                        all_mfrac_dem += lf_all;
                        all_idf_dem += info_occ;
                        all_idf_w += lf_all * info_occ;
                        all_bg_snr_sum += lf_all * bsnr_f;
                        if (abs_pe >= 0.0) {
                            all_wppm_sum += lf_all * abs_pe; all_wppm_den += lf_all;
                            double zs = abs_pe * inv_ms2_sig;
                            mass_ll_a -= lf_all * std::log1p(0.25 * zs * zs);
                        }
                    } else {
                        all_idf_dem += miss_occ;
                    }

                    if (!is_core) {
                        if (a_dem > 0.0) {
                            ++sec_n_demux;
                            sec_idf_dem += info_occ;
                            sec_idf_w += lf_all * info_occ;
                            if (abs_pe >= 0.0) { sec_wppm_sum += lf_all * abs_pe; sec_wppm_den += lf_all; }
                        } else {
                            sec_idf_dem += miss_occ;
                        }
                        if (both_hit) ++sec_n_both;
                        continue;
                    }

                    // Core (top-6) features — never diluted by weak #7..#12 fragments
                    if (is_staggered && (n_p0 > 0.0 || n_p1 > 0.0)) {
                        ratio_vec.push_back(std::min(n_p0, n_p1) / std::max(n_p0, n_p1));
                        if (n_p0 > 0.0 && n_p1 > 0.0) {
                            log_ratio_vec.push_back(std::log(n_p0 / n_p1));
                        }
                    }
                    const int b = detail::clamp_bin(tmz / BIN_W, N_BINS);
                    const double tol = std::max(0.0015, tmz * ms2_tol_ppm * 1e-6);
                    const double lam = 2.0 * tol * static_cast<double>(rho_row[b]) * mob_share;
                    const double p_hit = std::clamp(-std::expm1(-std::min(lam, 50.0)), 1e-9, 0.999999);
                    if (apex_hit) {
                        ++n_matched_raw;
                        matched_lfrac_raw += lf_c;
                        pll += -std::log(p_hit);
                        idf_raw += info_occ;
                        double pe = (ppm_den > 0.0) ? (ppm_num / ppm_den) : 0.0;
                        double ne = pe / ms2_tol_eff;
                        rms_sum += ne * ne;
                        ppms.push_back(pe);
                        double j_num = 0.0, j_den = 0.0;
                        int j_cnt = 0;
                        for (int32_t j = 0; j < W; ++j) {
                            int32_t u = w0 + j;
                            if (std::abs(u - tc) <= 3 && loc_raw[static_cast<size_t>(f * W + j)] > 0.0) {
                                double pw = loc_g[static_cast<size_t>(j)];
                                j_num += pw * std::abs(loc_ppm[static_cast<size_t>(f * W + j)] - pe);
                                j_den += pw;
                                ++j_cnt;
                            }
                        }
                        if (j_cnt >= 2 && j_den > 0.0) {
                            ppm_tstd_num += lf_c * (j_num / j_den);
                            ppm_tstd_den += lf_c;
                        }
                    } else {
                        pll += 0.25 * std::log(1.0 - p_hit);
                        idf_raw += miss_occ;
                    }
                    if (both_hit) ++n_apex_both;
                    if (a_dem > 0.0) {
                        ++n_demux;
                        matched_lfrac_dem += lf_c;
                        if (f < 3) ++n_top3_dem;
                        idf_dem += info_occ;
                        idf_w += lf_c * info_occ;
                        bg_snr_sum += lf_c * bsnr_f;
                        if (abs_pe >= 0.0) {
                            w_abs_ppm_sum += lf_c * abs_pe; w_abs_ppm_den += lf_c;
                            double zs = abs_pe * inv_ms2_sig;
                            mass_ll_c -= lf_c * std::log1p(0.25 * zs * zs);
                            tight_frac_c += lf_c / (1.0 + 0.25 * zs * zs);
                        }
                        if (a_dem > strongest_dem_a) {
                            strongest_dem_a = a_dem;
                            strongest_dem_f = static_cast<int>(f);
                        }
                    } else {
                        idf_dem += miss_occ;
                    }
                }
                if (all_n_matched_raw < min_frag_req || n_matched_raw < 1) continue;

                // Spectral similarity metrics: core (0..nf_core-1) & full (0..nf-1)
                double tot_raw = 0.0, tot_dem = 0.0;
                double dot_sr = 0.0, n_sr = 0.0;
                double dot_sd = 0.0, n_sd = 0.0;
                double dot_ld = 0.0, n_ld = 0.0, n_ll = 0.0;
                for (int64_t f = 0; f < nf_core; ++f) {
                    double ar = f_area_raw[static_cast<size_t>(f)];
                    double ad = f_area_dem[static_cast<size_t>(f)];
                    double wf = core_w[static_cast<size_t>(f)];
                    double lf = core_lin[static_cast<size_t>(f)];
                    tot_raw += ar; tot_dem += ad;
                    dot_sr += wf * std::sqrt(ar); n_sr += ar;
                    dot_sd += wf * std::sqrt(ad); n_sd += ad;
                    dot_ld += lf * ad; n_ld += ad * ad; n_ll += lf * lf;
                }
                if (n_sr <= 0.0) continue;
                const double lcos = std::clamp(dot_sr / std::sqrt(n_sr), 0.0, 1.0);
                const double lnsa = 1.0 - 2.0 * std::acos(lcos) / PI;
                const double lcos_dem = (n_sd > 0.0) ? std::clamp(dot_sd / std::sqrt(n_sd), 0.0, 1.0) : 0.0;
                const double lcos_lin = (n_ld > 0.0 && n_ll > 0.0) ? std::clamp(dot_ld / std::sqrt(n_ld * n_ll), 0.0, 1.0) : 0.0;

                double tot_all_dem = tot_dem;
                double a_dot_sd = 0.0, a_n_sd = 0.0, a_dot_ld = 0.0, a_n_ld = 0.0, a_n_ll = 0.0;
                for (int64_t f = 0; f < nf; ++f) {
                    if (f >= nf_core) {
                        tot_all_dem += f_area_dem[static_cast<size_t>(f)];
                    }
                    double ad = f_area_dem[static_cast<size_t>(f)];
                    double wf = lib_w[static_cast<size_t>(f)];
                    double lf = lib_lin[static_cast<size_t>(f)];
                    a_dot_sd += wf * std::sqrt(ad); a_n_sd += ad;
                    a_dot_ld += lf * ad; a_n_ld += ad * ad; a_n_ll += lf * lf;
                }
                const double all_lcos_dem = (a_n_sd > 0.0) ? std::clamp(a_dot_sd / std::sqrt(a_n_sd), 0.0, 1.0) : 0.0;
                const double all_lcos_lin = (a_n_ld > 0.0 && a_n_ll > 0.0) ? std::clamp(a_dot_ld / std::sqrt(a_n_ld * a_n_ll), 0.0, 1.0) : 0.0;
                double all_lcos_log = 0.0;
                if (tot_all_dem > 0.0) {
                    double d_lg = 0.0, na_lg = 0.0, nl_lg = 0.0;
                    for (int64_t f = 0; f < nf; ++f) {
                        double la = std::log1p(100.0 * f_area_dem[static_cast<size_t>(f)] / tot_all_dem);
                        double ll = std::log1p(100.0 * lib_lin[static_cast<size_t>(f)]);
                        d_lg += la * ll; na_lg += la * la; nl_lg += ll * ll;
                    }
                    if (na_lg > 0.0 && nl_lg > 0.0) all_lcos_log = std::clamp(d_lg / std::sqrt(na_lg * nl_lg), 0.0, 1.0);
                }

                // Core log-space cosine, Pearson, Spearman, clipped, and drop-top1-interferer
                double lcos_log = 0.0, lpear = 0.0, lspear = 0.0, lcos_clip = 0.0, lcos_notop1 = lcos_dem;
                if (tot_dem > 0.0) {
                    double d_lg = 0.0, na_lg = 0.0, nl_lg = 0.0;
                    double obs_sq[16], obs_d[16], lib_d[16];
                    int64_t m_cap = nf_core < 16 ? nf_core : 16;
                    tmp_vec.clear();
                    for (int64_t f = 0; f < nf_core; ++f) {
                        double ad = f_area_dem[static_cast<size_t>(f)];
                        double lf = core_lin[static_cast<size_t>(f)];
                        double la = std::log1p(100.0 * ad / tot_dem);
                        double ll = std::log1p(100.0 * lf);
                        d_lg += la * ll; na_lg += la * la; nl_lg += ll * ll;
                        obs_sq[f] = std::sqrt(ad);
                        obs_d[f] = ad;
                        lib_d[f] = lf;
                        if (ad > 0.0 && lf > 1e-6) tmp_vec.push_back(ad / lf);
                    }
                    if (na_lg > 0.0 && nl_lg > 0.0) lcos_log = std::clamp(d_lg / std::sqrt(na_lg * nl_lg), 0.0, 1.0);
                    lpear = dia_detail::pearson_corr(obs_sq, core_w.data(), m_cap);
                    lspear = dia_detail::spearman_small(obs_d, lib_d, m_cap);

                    if (!tmp_vec.empty()) {
                        double med_scale = dia_detail::median_inplace(tmp_vec);
                        double dc = 0.0, nc = 0.0;
                        int worst_f = -1;
                        double worst_exc = 0.0;
                        for (int64_t f = 0; f < nf_core; ++f) {
                            double ad = f_area_dem[static_cast<size_t>(f)];
                            double lf = core_lin[static_cast<size_t>(f)];
                            double cap = med_scale * lf;
                            double ac = std::min(ad, cap);
                            dc += core_w[static_cast<size_t>(f)] * std::sqrt(ac);
                            nc += ac;
                            double exc = ad - cap;
                            if (exc > worst_exc) { worst_exc = exc; worst_f = static_cast<int>(f); }
                        }
                        if (nc > 0.0) lcos_clip = std::clamp(dc / std::sqrt(nc), 0.0, 1.0);
                        if (worst_f >= 0 && nf_core >= 3) {
                            double dn = 0.0, nn = 0.0, ln = 0.0;
                            for (int64_t f = 0; f < nf_core; ++f) {
                                if (static_cast<int>(f) == worst_f) continue;
                                double ad = f_area_dem[static_cast<size_t>(f)];
                                double wf = core_w[static_cast<size_t>(f)];
                                dn += wf * std::sqrt(ad);
                                nn += ad;
                                ln += wf * wf;
                            }
                            if (nn > 0.0 && ln > 0.0) lcos_notop1 = std::clamp(dn / std::sqrt(nn * ln), 0.0, 1.0);
                        }
                    }
                }

                // Staggered cycle-consistency metrics (core)
                double stag_ar = 0.0, stag_mr = 0.0, stag_sc = 0.0, stag_lmad = 0.0, stag_tc = 0.0;
                const double stag_df = (tot_raw > 0.0) ? std::clamp(tot_dem / tot_raw, 0.0, 1.0) : 0.0;
                if (is_staggered) {
                    double mn_s = 0.0, mx_s = 0.0, d01 = 0.0, n0 = 0.0, n1 = 0.0;
                    for (int64_t f = 0; f < nf_core; ++f) {
                        double a0 = f_area_p0[static_cast<size_t>(f)];
                        double a1 = f_area_p1[static_cast<size_t>(f)];
                        double wf = core_w[static_cast<size_t>(f)];
                        mn_s += wf * std::min(a0, a1);
                        mx_s += wf * std::max(a0, a1);
                        d01 += std::sqrt(a0 * a1);
                        n0 += a0; n1 += a1;
                    }
                    stag_ar = (mx_s > 0.0) ? std::clamp(mn_s / mx_s, 0.0, 1.0) : 0.0;
                    stag_mr = dia_detail::median_inplace(ratio_vec);
                    stag_sc = (n0 > 0.0 && n1 > 0.0) ? std::clamp(d01 / std::sqrt(n0 * n1), 0.0, 1.0) : 0.0;
                    if (log_ratio_vec.size() >= 2) {
                        double mlr = dia_detail::median_inplace(log_ratio_vec);
                        for (double& v : log_ratio_vec) v = std::abs(v - mlr);
                        stag_lmad = 1.4826 * dia_detail::median_inplace(log_ratio_vec);
                    } else if (log_ratio_vec.size() == 1) {
                        stag_lmad = std::abs(log_ratio_vec[0]);
                    } else {
                        stag_lmad = 3.0;
                    }
                    stag_tc = dia_detail::pearson_corr(loc_c_p0.data(), loc_c_p1.data(), W);
                }

                DiaPeakHit h{};
                h.prec_idx = prec_global_idx[pi];
                h.peak_rank = static_cast<int32_t>(pk_i);
                for (size_t k = 0; k < picks.size(); ++k) if (picks[k].slice == slice && picks[k].t == tc) h.peak_rank = static_cast<int32_t>(k);
                h.apex_scan_idx = win_scans[tc];
                h.rt_apex = win_rt[static_cast<size_t>(tc)];
                h.fwhm_scans = fwhm;
                h.is_staggered = is_staggered ? 1 : 0;
                const double cos_use = is_staggered ? lcos_dem : lcos;
                const double stag_bonus = is_staggered ? (4.0 * stag_sc + 2.0 * stag_tc) : 0.0;
                // Gaussian-weighted MS2 TIC across [w0, w1) and sub-scan RT apex centroid dispersion
                double g_tic = 0.0;
                for (int32_t j = 0; j < W; ++j) g_tic += loc_g[static_cast<size_t>(j)] * scan_tic[static_cast<size_t>(w0 + j)];
                const double lib_ifrac = (g_tic > 1e-12) ? std::clamp(tot_raw / g_tic, 0.0, 1.0) : 0.0;

                // How far the fragments are from the ratios that the library gives them.
                double lrmad = 3.0;
                tmp_vec.clear();
                for (int64_t f = 0; f < nf_core; ++f) {
                    const double ad = (tot_dem > 0.0) ? f_area_dem[static_cast<size_t>(f)] : f_area_raw[static_cast<size_t>(f)];
                    const double lf = core_lin[static_cast<size_t>(f)];
                    if (ad > 0.0 && lf > 1e-6) tmp_vec.push_back(std::log(ad / lf));
                }
                double rdev_max_exc = 0.0, rdev_min_def = 0.0, rdev_frac_exc2 = 0.0, rdev_skew = 0.0;
                if (tmp_vec.size() >= 2) {
                    std::sort(tmp_vec.begin(), tmp_vec.end());
                    const size_t kk = tmp_vec.size();
                    const double m_lr = (kk & 1U) ? tmp_vec[kk / 2] : 0.5 * (tmp_vec[kk / 2 - 1] + tmp_vec[kk / 2]);
                    rdev_max_exc = std::min(10.0, tmp_vec.back() - m_lr);
                    rdev_min_def = std::min(10.0, m_lr - tmp_vec.front());
                    int n_exc2 = 0;
                    for (double v : tmp_vec) { if (v - m_lr > 0.6931471805599453) ++n_exc2; }
                    rdev_frac_exc2 = static_cast<double>(n_exc2) / static_cast<double>(kk);
                    if (kk >= 3) {
                        auto qat = [&](double q) -> double {
                            const double pos = q * static_cast<double>(kk - 1);
                            const size_t lo = static_cast<size_t>(pos);
                            const size_t hi = std::min(kk - 1, lo + 1);
                            return tmp_vec[lo] + (pos - static_cast<double>(lo)) * (tmp_vec[hi] - tmp_vec[lo]);
                        };
                        rdev_skew = std::clamp((qat(0.75) + qat(0.25)) - 2.0 * m_lr, -10.0, 10.0);
                    }
                    for (double& v : tmp_vec) v = std::abs(v - m_lr);
                    lrmad = std::min(5.0, 1.4826 * dia_detail::median_inplace(tmp_vec));
                }
                h.lib_cos = lcos;
                h.lib_nsa = lnsa;
                h.lib_cos_demux = lcos_dem;
                h.lib_cos_lin_demux = lcos_lin;
                h.lib_cos_log_demux = lcos_log;
                h.lib_pearson_demux = lpear;
                h.lib_cos_no_top1 = lcos_notop1;
                h.lib_cos_clipped = lcos_clip;
                h.lib_spearman = lspear;
                h.n_frag_matched = static_cast<double>(n_matched_raw);
                h.n_frag_demux = static_cast<double>(n_demux);
                h.n_frag_apex_both = static_cast<double>(n_apex_both);
                h.frac_frag_demux = static_cast<double>(n_demux) * inv_nf_core;
                h.matched_lib_frac_raw = matched_lfrac_raw;
                h.matched_lib_frac_demux = matched_lfrac_dem;
                h.n_top3_demux = static_cast<double>(n_top3_dem);
                h.top_frag_rank_match = (strongest_dem_f >= 0) ? (1.0 / static_cast<double>(1 + strongest_dem_f)) : 0.0;
                h.stag_area_ratio = stag_ar;
                h.stag_med_ratio = stag_mr;
                h.stag_spec_cos = stag_sc;
                h.stag_log_ratio_mad = stag_lmad;
                h.stag_trace_corr = stag_tc;
                h.stag_demux_frac = stag_df;
                h.apex_snr = snr;
                h.frag_bg_snr = bg_snr_sum;
                h.delta_apex_sm = delta_sm;
                h.poisson_ll = pll;
                h.idf_ll_raw = idf_raw;
                h.idf_ll_demux = idf_dem;
                h.idf_ll_w = idf_w;
                h.frag_rms_err = std::sqrt(rms_sum / static_cast<double>(n_matched_raw));
                h.frag_w_abs_ppm = (w_abs_ppm_den > 0.0) ? (w_abs_ppm_sum / (w_abs_ppm_den * ms2_tol_eff)) : 1.0;
                h.frag_ppm_trace_std = (ppm_tstd_den > 0.0) ? (ppm_tstd_num / (ppm_tstd_den * ms2_tol_eff)) : 1.0;
                h.xic_area = (tot_dem > 0.0) ? tot_dem : tot_raw;
                h.lib_int_frac = lib_ifrac;
                h.lib_log_ratio_mad = lrmad;
                h.rdev_max_exc = rdev_max_exc;
                h.rdev_min_def = rdev_min_def;
                h.rdev_frac_exc2 = rdev_frac_exc2;
                h.rdev_skew = rdev_skew;
                h.all_lib_cos_demux = all_lcos_dem;
                h.all_lib_cos_lin_demux = all_lcos_lin;
                h.all_lib_cos_log_demux = all_lcos_log;
                h.all_n_matched = static_cast<double>(all_n_matched_raw);
                h.all_n_demux = static_cast<double>(all_n_demux);
                h.all_matched_lib_frac_demux = all_mfrac_dem;
                h.all_idf_dem = all_idf_dem;
                h.all_idf_w = all_idf_w;
                h.all_frag_bg_snr = all_bg_snr_sum;
                h.all_w_abs_ppm = (all_wppm_den > 0.0) ? (all_wppm_sum / (all_wppm_den * ms2_tol_eff)) : 1.0;
                h.sec_n_demux = static_cast<double>(sec_n_demux);
                h.sec_n_both = static_cast<double>(sec_n_both);
                h.sec_idf_dem = sec_idf_dem;
                h.sec_idf_w = sec_idf_w;
                h.sec_w_abs_ppm = (sec_wppm_den > 0.0) ? (sec_wppm_sum / (sec_wppm_den * ms2_tol_eff)) : 1.0;
                h.frag_mass_ll = mass_ll_c;
                h.all_frag_mass_ll = mass_ll_a;
                h.frag_tight_frac = tight_frac_c;
                if (!ppms.empty()) {
                    h.frag_med_ppm = dia_detail::median_inplace(ppms);
                    for (double& v : ppms) v = std::abs(v - h.frag_med_ppm);
                    h.frag_mad_ppm = 1.4826 * dia_detail::median_inplace(ppms);
                }
                double gate_z = 0.0;
                if (gate != nullptr && !gate->promising(h, 0, gate_z)) continue;

                // Co-elution (exact leave-one-out cosine & mean-centered Pearson on demux and raw)
                loc_tr_a.resize(static_cast<size_t>(W));
                loc_other.resize(static_cast<size_t>(W));
                f_coel_p.assign(static_cast<size_t>(nf), 0.0);
                tmp_vec.clear();
                ratio_vec.clear(); // reuse for leave-one-out cosine
                double cp_sum = 0.0, cp_wsum = 0.0;
                double cc_sum = 0.0, cc_wsum = 0.0;
                double cr_sum = 0.0, cr_wsum = 0.0;
                const double* base_c = (tot_dem > 0.0) ? loc_c_dem.data() : loc_c_raw.data();
                const double* base_x = (tot_dem > 0.0) ? loc_dem.data() : loc_raw.data();
                const double* base_sq = (tot_dem > 0.0) ? loc_sq_dem.data() : loc_sq_raw.data();
                for (int64_t f = 0; f < nf_core; ++f) {
                    const double wf = core_w[static_cast<size_t>(f)];
                    const double lf = core_lin[static_cast<size_t>(f)];
                    double fn = 0.0, on = 0.0, fd = 0.0;
                    for (int32_t j = 0; j < W; ++j) {
                        double fv = base_sq[static_cast<size_t>(f * W + j)];
                        double ov = std::max(0.0, base_c[j] - wf * fv);
                        loc_tr_a[static_cast<size_t>(j)] = fv;
                        loc_other[static_cast<size_t>(j)] = ov;
                        fn += fv * fv; on += ov * ov; fd += fv * ov;
                    }
                    if (fn > 1e-24 && on > 1e-24) {
                        double c = std::clamp(fd / std::sqrt(fn * on), 0.0, 1.0);
                        ratio_vec.push_back(c);
                        cc_sum += wf * c; cc_wsum += wf;
                        double pc = dia_detail::pearson_corr(loc_tr_a.data(), loc_other.data(), W);
                        f_coel_p[static_cast<size_t>(f)] = pc;
                        tmp_vec.push_back(pc);
                        cp_sum += lf * pc; cp_wsum += lf;
                    }
                    double rfn = 0.0, ron = 0.0;
                    for (int32_t j = 0; j < W; ++j) {
                        double fv = loc_sq_raw[static_cast<size_t>(f * W + j)];
                        double ov = std::max(0.0, loc_c_raw[static_cast<size_t>(j)] - wf * fv);
                        loc_tr_a[static_cast<size_t>(j)] = fv;
                        loc_other[static_cast<size_t>(j)] = ov;
                        rfn += fv * fv; ron += ov * ov;
                    }
                    if (rfn > 1e-24 && ron > 1e-24) {
                        cr_sum += lf * dia_detail::pearson_corr(loc_tr_a.data(), loc_other.data(), W);
                        cr_wsum += lf;
                    }
                }
                const double c_med = dia_detail::median_inplace(ratio_vec);
                const double c_mean = (cc_wsum > 0.0) ? (cc_sum / cc_wsum) : 0.0;
                const double cp_med = dia_detail::median_inplace(tmp_vec);
                const double cp_wmean = (cp_wsum > 0.0) ? (cp_sum / cp_wsum) : 0.0;
                const double cr_wmean = (cr_wsum > 0.0) ? (cr_sum / cr_wsum) : 0.0;

                // Full-spectrum & secondary-tier co-elution against core composite trace
                double all_cp_sum = 0.0, all_cp_wsum = 0.0, sec_cp_val = 0.0;
                if (nf > nf_core && tot_all_dem > 0.0) {
                    for (int64_t f = 0; f < nf; ++f) {
                        if (f_area_dem[static_cast<size_t>(f)] <= 0.0) continue;
                        double wf = lib_w[static_cast<size_t>(f)];
                        double lf = lib_lin[static_cast<size_t>(f)];
                        double fn = 0.0, on = 0.0;
                        for (int32_t j = 0; j < W; ++j) {
                            double fv = loc_sq_dem[static_cast<size_t>(f * W + j)];
                            double ov = std::max(0.0, loc_c_all_dem[static_cast<size_t>(j)] - wf * fv);
                            loc_tr_a[static_cast<size_t>(j)] = fv;
                            loc_other[static_cast<size_t>(j)] = ov;
                            fn += fv * fv; on += ov * ov;
                        }
                        if (fn > 1e-24 && on > 1e-24) {
                            all_cp_sum += lf * dia_detail::pearson_corr(loc_tr_a.data(), loc_other.data(), W);
                            all_cp_wsum += lf;
                        }
                    }
                    if (sec_n_demux > 0) {
                        sec_cp_val = dia_detail::pearson_corr(loc_c_sec_dem.data(), base_c, W);
                    }
                }
                const double all_cp_wmean = (nf > nf_core) ? ((all_cp_wsum > 0.0) ? (all_cp_sum / all_cp_wsum) : 0.0) : cp_wmean;

                // Pairwise Pearson among top-3 library fragments (demux)
                double cp_top3 = 0.0;
                int cp_top3_cnt = 0;
                const int64_t n_t3 = std::min<int64_t>(nf_core, 3);
                loc_tr_b.resize(static_cast<size_t>(W));
                for (int64_t a = 0; a < n_t3; ++a) {
                    if (f_area_dem[static_cast<size_t>(a)] <= 0.0) continue;
                    for (int32_t j = 0; j < W; ++j) loc_tr_a[static_cast<size_t>(j)] = loc_sq_dem[static_cast<size_t>(a * W + j)];
                    for (int64_t b = a + 1; b < n_t3; ++b) {
                        if (f_area_dem[static_cast<size_t>(b)] <= 0.0) continue;
                        for (int32_t j = 0; j < W; ++j) loc_tr_b[static_cast<size_t>(j)] = loc_sq_dem[static_cast<size_t>(b * W + j)];
                        cp_top3 += dia_detail::pearson_corr(loc_tr_a.data(), loc_tr_b.data(), W);
                        ++cp_top3_cnt;
                    }
                }
                if (cp_top3_cnt > 0) cp_top3 /= static_cast<double>(cp_top3_cnt);

                // Co-elution-weighted demux library cosine (core)
                double lcos_coel = 0.0;
                if (tot_dem > 0.0) {
                    double dc = 0.0, nc = 0.0;
                    for (int64_t f = 0; f < nf_core; ++f) {
                        double cw = std::max(0.0, f_coel_p[static_cast<size_t>(f)]);
                        double ac = f_area_dem[static_cast<size_t>(f)] * cw;
                        dc += core_w[static_cast<size_t>(f)] * std::sqrt(ac);
                        nc += ac;
                    }
                    if (nc > 0.0) lcos_coel = std::clamp(dc / std::sqrt(nc), 0.0, 1.0);
                }

                // Apex-scan spectral consistency vs Gaussian-weighted apex area (core)
                double apex_spec_cos = 0.0;
                {
                    const int32_t cj = tc - w0;
                    double ds = 0.0, ns1 = 0.0, ns2 = 0.0;
                    for (int64_t f = 0; f < nf_core; ++f) {
                        double v1 = base_x[static_cast<size_t>(f * W + cj)];
                        double v2 = (tot_dem > 0.0) ? f_area_dem[static_cast<size_t>(f)] : f_area_raw[static_cast<size_t>(f)];
                        ds += std::sqrt(v1 * v2);
                        ns1 += v1; ns2 += v2;
                    }
                    if (ns1 > 0.0 && ns2 > 0.0) apex_spec_cos = std::clamp(ds / std::sqrt(ns1 * ns2), 0.0, 1.0);
                }

                // Apex Gaussian shape correlation (sqrt-space Gaussian!) & left-right symmetry
                const double gauss_corr = dia_detail::pearson_corr(base_c, loc_g_sq.data(), W);
                double peak_sym = 0.0;
                int32_t sym_r = std::min(tc - w0, (w1 - 1) - tc);
                if (sym_r >= 3) {
                    const int32_t cj = tc - w0;
                    for (int32_t d = 0; d < sym_r; ++d) {
                        loc_tr_a[static_cast<size_t>(d)] = base_c[cj - 1 - d];
                        loc_tr_b[static_cast<size_t>(d)] = base_c[cj + 1 + d];
                    }
                    peak_sym = dia_detail::pearson_corr(loc_tr_a.data(), loc_tr_b.data(), sym_r);
                }

                // Where the middle of every fragment's trace is.
                frag_cents.clear();
                double fc_num[16], fc_w[16];
                int fc_cnt = 0;
                for (int64_t f = 0; f < nf_core && fc_cnt < 16; ++f) {
                    double tn = 0.0, td = 0.0;
                    for (int32_t j = 0; j < W; ++j) {
                        const double v = base_x[static_cast<size_t>(f * W + j)];
                        if (v > 0.0) { tn += static_cast<double>(w0 + j) * v; td += v; }
                    }
                    if (td > 0.0) {
                        const double cm = tn / td;
                        frag_cents.push_back(cm);
                        fc_num[fc_cnt] = cm;
                        fc_w[fc_cnt] = core_lin[static_cast<size_t>(f)];
                        ++fc_cnt;
                    }
                }
                double med_fcent = static_cast<double>(tc);
                double f_rt_disp = 2.0;
                if (fc_cnt >= 2) {
                    med_fcent = dia_detail::median_inplace(frag_cents);
                    double dn = 0.0, dd = 0.0;
                    for (int k = 0; k < fc_cnt; ++k) {
                        dn += fc_w[k] * std::abs(fc_num[k] - med_fcent);
                        dd += fc_w[k];
                    }
                    f_rt_disp = (dd > 0.0) ? std::min(3.0, (dn / dd) / sig) : 2.0;
                }
                h.lib_cos_coel = lcos_coel;
                h.coelute_med = c_med;
                h.coelute_mean = c_mean;
                h.coel_p_wmean = cp_wmean;
                h.coel_p_med = cp_med;
                h.coel_p_top3 = cp_top3;
                h.coel_p_raw_wmean = cr_wmean;
                h.coel_gauss_corr = gauss_corr;
                h.coel_peak_sym = peak_sym;
                h.frag_rt_disp = f_rt_disp;
                h.all_coel_p_wmean = all_cp_wmean;
                h.sec_coel_p = sec_cp_val;
                h.coel_apex_spec_cos = apex_spec_cos;
                if (gate != nullptr && !gate->promising(h, 1, gate_z)) continue;

                if (!looked_up) {
                    look_up_survey();
                    look_up_series();
                    looked_up = true;
                }
                // MS1 envelope & MS1-MS2 / M0-M+1 co-elution & temporal ppm stability
                double ms1_cos = 0.0, ms1_ppm = 0.0, ms1_area = 0.0, ms1_ms2 = 0.0, ms1_ic = 0.0, ms1_m1f = 0.0, ms1_bsnr = 0.0;
                double ms1_ppm_tstd = 1.0, ms1_m1_err = 1.0, ms1_m0_fsc = 0.0, ms1_m1_fsc = 0.0;
                if (do_ms1) {
                    for (int k = 0; k < 4; ++k) loc_ms1[k].assign(static_cast<size_t>(W), 0.0);
                    loc_ms1_ppm.assign(static_cast<size_t>(W), 0.0);
                    const int32_t mw0 = win_to_ms1[static_cast<size_t>(w0)];
                    const int32_t mw1 = win_to_ms1[static_cast<size_t>(w1 - 1)];
                    const int32_t mex0 = win_to_ms1[static_cast<size_t>(ex0)];
                    const int32_t mex1 = win_to_ms1[static_cast<size_t>(ex1 - 1)];
                    double m_in_int = 0.0;
                    double m0_ppm_num = 0.0, m0_ppm_den = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        if (ms1_hits[k].empty()) continue;
                        for (const auto& mh : ms1_hits[k]) {
                            if (k == 1 && mh.lt >= mex0 && mh.lt <= mex1) {
                                m_in_int += static_cast<double>(mh.inten);
                            }
                            if (mh.lt < mw0 || mh.lt > mw1) continue;
                            for (int32_t j = 0; j < W; ++j) {
                                if (win_to_ms1[static_cast<size_t>(w0 + j)] == mh.lt) {
                                    loc_ms1[k][static_cast<size_t>(j)] = static_cast<double>(mh.inten);
                                    if (k == 1) {
                                        loc_ms1_ppm[static_cast<size_t>(j)] = static_cast<double>(mh.ppm);
                                        double pw = loc_g[static_cast<size_t>(j)] * std::sqrt(static_cast<double>(mh.inten));
                                        m0_ppm_num += pw * static_cast<double>(mh.ppm);
                                        m0_ppm_den += pw;
                                    }
                                }
                            }
                        }
                    }
                    double ma[4] = {0.0, 0.0, 0.0, 0.0};
                    int m0_sc = 0, m1_sc = 0;
                    for (int32_t j = 0; j < W; ++j) {
                        double gv = loc_g[static_cast<size_t>(j)];
                        for (int k = 0; k < 4; ++k) ma[k] += gv * loc_ms1[k][static_cast<size_t>(j)];
                        if (loc_ms1[1][static_cast<size_t>(j)] > 0.0) ++m0_sc;
                        if (loc_ms1[2][static_cast<size_t>(j)] > 0.0) ++m1_sc;
                    }
                    ms1_m0_fsc = static_cast<double>(m0_sc) / static_cast<double>(W);
                    ms1_m1_fsc = static_cast<double>(m1_sc) / static_cast<double>(W);
                    double nobs = std::sqrt(ma[1] * ma[1] + ma[2] * ma[2] + ma[3] * ma[3]);
                    if (nobs > 0.0) {
                        ms1_cos = std::clamp((ma[1] * theo_iso[0] + ma[2] * theo_iso[1] + ma[3] * theo_iso[2]) / nobs, 0.0, 1.0);
                    }
                    if (ma[1] > 0.0 && theo_iso[0] > 0.0) {
                        ms1_m1_err = std::min(3.0, std::abs((ma[2] / ma[1]) - (theo_iso[1] / theo_iso[0])));
                    }
                    ms1_area = ma[1] + ma[2];
                    if (m0_ppm_den > 0.0) {
                        ms1_ppm = m0_ppm_num / m0_ppm_den;
                        double jn = 0.0, jd = 0.0;
                        int jc = 0;
                        int32_t last_mlt = -1;
                        for (int32_t j = 0; j < W; ++j) {
                            if (loc_ms1[1][static_cast<size_t>(j)] > 0.0) {
                                int32_t mlt = win_to_ms1[static_cast<size_t>(w0 + j)];
                                if (mlt != last_mlt) {
                                    last_mlt = mlt;
                                    double pw = loc_g[static_cast<size_t>(j)];
                                    jn += pw * std::abs(loc_ms1_ppm[static_cast<size_t>(j)] - ms1_ppm);
                                    jd += pw;
                                    ++jc;
                                }
                            }
                        }
                        if (jc >= 2 && jd > 0.0) ms1_ppm_tstd = std::min(2.0, (jn / jd) / ms1_tol_eff);
                    }
                    if (ma[0] + ma[1] > 0.0) ms1_m1f = ma[0] / (ma[0] + ma[1]);
                    if (ma[1] > 0.0) {
                        for (int32_t j = 0; j < W; ++j) loc_tr_a[static_cast<size_t>(j)] = std::sqrt(loc_ms1[1][static_cast<size_t>(j)]);
                        ms1_ms2 = dia_detail::pearson_corr(loc_tr_a.data(), base_c, W);
                        if (ma[2] > 0.0) {
                            for (int32_t j = 0; j < W; ++j) loc_tr_b[static_cast<size_t>(j)] = std::sqrt(loc_ms1[2][static_cast<size_t>(j)]);
                            ms1_ic = dia_detail::pearson_corr(loc_tr_a.data(), loc_tr_b.data(), W);
                        }
                    }
                    int32_t mn_out = std::max<int32_t>(1, n_ms1_seen - (mex1 - mex0 + 1));
                    double m_bg = std::max(0.0, ms1_m0_tot_int - m_in_int) / static_cast<double>(mn_out);
                    ms1_bsnr = std::log1p((ma[1] / std::max(gsum_tot, 1e-12)) / std::max(m_bg, 1.0));
                }

                double ms1_rt_diff = 2.0;
                if (do_ms1 && ms1_area > 0.0) {
                    double mn = 0.0, md = 0.0;
                    for (int32_t j = 0; j < W; ++j) {
                        double mv = loc_ms1[1][static_cast<size_t>(j)];
                        if (mv > 0.0) { mn += static_cast<double>(w0 + j) * mv; md += mv; }
                    }
                    if (md > 0.0) ms1_rt_diff = std::min(3.0, std::abs((mn / md) - med_fcent) / sig);
                }

                // Evaluate complementary b/y ions & their composite elution chromatogram at this apex tc
                double x_nh = 0.0, x_fr = 0.0, x_nb = 0.0, x_idf = 0.0, x_hs = 0.0, x_sc = 0.0;
                double x_coel = 0.0, x_gauss = 0.0, x_ppm_rms = 1.0, x_ifrac = lib_ifrac;
                if (do_xby && xby_n_extra_theo > 0 && xby_seq_len >= 5) {
                    uint8_t b_ladder[66] = {};
                    uint8_t y_ladder[66] = {};
                    loc_xby_tr.assign(static_cast<size_t>(W), 0.0);
                    int nb_ex = 0, ny_ex = 0, nh_ex = 0, nboth_ex = 0;
                    double sum_sqi = 0.0, x_ppm_sq = 0.0, x_g_area = 0.0;
                    const size_t n_ions = xby_mz.size();
                    for (size_t ii = 0; ii < n_ions; ++ii) {
                        const int16_t eslot = xby_lib_slot[ii];
                        if (eslot >= 0) {
                            if (f_apex_hit[eslot]) {
                                int16_t num = xby_num[ii];
                                if (num >= 0 && num < 66) {
                                    if (xby_type[ii] == 0) b_ladder[num] = 1; else y_ladder[num] = 1;
                                }
                            }
                            continue;
                        }
                        int32_t h0 = xby_hit_off[ii];
                        int32_t h1 = xby_hit_off[ii + 1];
                        const bool is_extra = (xby_is_lib[ii] == 0);
                        bool hit1 = false, hit_p0 = false, hit_p1 = false;
                        float best_i = 0.0f;
                        float best_e = 0.0f;
                        int32_t around = 0;
                        for (int32_t hi = h0; hi < h1; ++hi) {
                            int32_t lt = xby_hit_lt[static_cast<size_t>(hi)];
                            float iv = xby_hit_i[static_cast<size_t>(hi)];
                            if (lt >= w0 && lt < w1) ++around;
                            if (is_extra && lt >= w0 && lt < w1 && iv > 0.0f) {
                                int32_t j = lt - w0;
                                loc_xby_tr[static_cast<size_t>(j)] += std::sqrt(static_cast<double>(iv));
                                x_g_area += loc_g[static_cast<size_t>(j)] * static_cast<double>(iv);
                            }
                            int32_t dt = std::abs(lt - tc);
                            if (dt <= 2) {
                                if (par[static_cast<size_t>(lt)] == 0) hit_p0 = true; else hit_p1 = true;
                                if (dt <= 1) {
                                    hit1 = true;
                                    if (iv > best_i) {
                                        best_i = iv;
                                        best_e = xby_hit_ppm[static_cast<size_t>(hi)];
                                    }
                                }
                            }
                        }
                        if (hit1) {
                            int16_t num = xby_num[ii];
                            if (num >= 0 && num < 66) {
                                if (xby_type[ii] == 0) b_ladder[num] = 1; else y_ladder[num] = 1;
                            }
                        }
                        if (is_extra) {
                            // How often an ion of this mass is seen by chance, outside the window of the candidate.
                            const double po = std::clamp((static_cast<double>(xby_count[ii] - around) + 0.5) / (static_cast<double>(std::max<int32_t>(1, t1_pad - t0_pad - W)) + 1.0), 1e-6, 0.999999);
                            if (hit1) {
                                ++nh_ex;
                                if (xby_type[ii] == 0) ++nb_ex; else ++ny_ex;
                                x_idf += -std::log(po);
                                sum_sqi += std::sqrt(static_cast<double>(best_i));
                                double ne = static_cast<double>(best_e) / ms2_tol_eff;
                                x_ppm_sq += ne * ne;
                            } else {
                                x_idf += 0.1 * std::log(1.0 - po);
                            }
                            if (is_staggered ? (hit_p0 && hit_p1) : hit1) ++nboth_ex;
                        }
                    }
                    int max_b = 0, cur_b = 0, max_y = 0, cur_y = 0;
                    for (int k = 1; k < xby_seq_len && k < 66; ++k) {
                        if (b_ladder[k]) { if (++cur_b > max_b) max_b = cur_b; } else cur_b = 0;
                        if (y_ladder[k]) { if (++cur_y > max_y) max_y = cur_y; } else cur_y = 0;
                    }
                    x_nh = static_cast<double>(nh_ex);
                    x_fr = x_nh / static_cast<double>(xby_n_extra_theo);
                    x_nb = static_cast<double>(nboth_ex);
                    double ref_sq = std::max(1.0, std::sqrt(tot_raw));
                    x_hs = std::lgamma(1.0 + static_cast<double>(nb_ex))
                           + std::lgamma(1.0 + static_cast<double>(ny_ex))
                           + std::log1p(sum_sqi / ref_sq);
                    x_sc = static_cast<double>(max_b + max_y) / static_cast<double>(std::max<int32_t>(1, 2 * (xby_seq_len - 1)));
                    if (x_g_area > 0.0) {
                        x_coel = dia_detail::pearson_corr(loc_xby_tr.data(), base_c, W);
                        x_gauss = dia_detail::pearson_corr(loc_xby_tr.data(), loc_g_sq.data(), W);
                    }
                    if (nh_ex > 0) x_ppm_rms = std::sqrt(x_ppm_sq / static_cast<double>(nh_ex));
                    x_ifrac = (g_tic > 1e-12) ? std::clamp((tot_raw + x_g_area) / g_tic, 0.0, 1.0) : 0.0;
                }
                h.ms1_iso_cos = ms1_cos;
                h.ms1_ms2_coelute = ms1_ms2;
                h.ms1_iso_coelute = ms1_ic;
                h.ms1_m1_frac = ms1_m1f;
                h.ms1_ppm = ms1_ppm;
                h.ms1_area = ms1_area;
                h.ms1_bg_snr = ms1_bsnr;
                h.xby_n_hit = x_nh;
                h.xby_frac = x_fr;
                h.xby_n_both = x_nb;
                h.xby_idf_ll = x_idf;
                h.xby_hyperscore = x_hs;
                h.xby_series_cont = x_sc;
                h.xby_coel_p = x_coel;
                h.xby_gauss_corr = x_gauss;
                h.xby_ppm_rms = x_ppm_rms;
                h.xby_int_frac = x_ifrac;
                h.ms1_ms2_rt_diff = ms1_rt_diff;
                h.ms1_ms2_area_ratio = std::log1p(ms1_area / std::max(h.xic_area, 1.0));
                h.ms1_ppm_trace_std = ms1_ppm_tstd;
                h.ms1_iso_m1_err = ms1_m1_err;
                h.ms1_m0_frac_scans = ms1_m0_fsc;
                h.ms1_m1_frac_scans = ms1_m1_fsc;
                if (by_mobility) {
                    mob_of.clear();
                    double all_w = 0.0;
                    for (int64_t f = 0; f < nf; ++f) {
                        double sum = 0.0, at = 0.0;
                        for (int32_t hi = hit_off[static_cast<size_t>(f)]; hi < hit_off[static_cast<size_t>(f + 1)]; ++hi) {
                            const auto& sh = all_hits[static_cast<size_t>(hi)];
                            if (sh.lt < w0 || sh.lt >= w1) continue;
                            const double w = g_wt[static_cast<size_t>(sh.lt - tc + half_w)] * static_cast<double>(sh.inten);
                            sum += w; at += w * static_cast<double>(sh.mobility);
                        }
                        if (sum > 0.0) { mob_of.emplace_back(at / sum, lib_w[static_cast<size_t>(f)]); all_w += lib_w[static_cast<size_t>(f)]; }
                    }
                    std::sort(mob_of.begin(), mob_of.end());
                    double seen = 0.0, middle = 0.0, apart = 0.0;
                    for (const auto& [m, w] : mob_of) { seen += w; middle = m; if (seen >= 0.5 * all_w) break; }
                    for (const auto& [m, w] : mob_of) apart += w * std::abs(m - middle);
                    h.mobility = static_cast<float>(middle);
                    h.mobility_spread = static_cast<float>(apart / std::max(all_w, 1e-12));
                    double sum = 0.0, at = 0.0;
                    const int32_t m_tc = n_ms1 > 0 ? win_to_ms1[static_cast<size_t>(tc)] : 0;
                    if (do_ms1)
                        for (size_t q = 0; q < ms1_hits[1].size(); ++q)
                            if (std::abs(ms1_hits[1][q].lt - m_tc) <= 2) { sum += static_cast<double>(ms1_hits[1][q].inten); at += static_cast<double>(ms1_hits[1][q].inten) * static_cast<double>(ms1_mob[q]); }
                    h.mobility_survey = sum > 0.0 ? static_cast<float>(at / sum) : 0.0f;
                }
                // Beside the other candidates of its window; as if it were alone until they are known.
                h.nnls_frac = 1.0;
                h.nnls_cos = cos_use;
                h.nnls_interf_frac = 0.0;
                h.nnls_r2_gain = cos_use * cos_use;
                h.nnls_n_comp = 0.0;
                h.comp_n_unshared = static_cast<double>(n_demux);
                h.comp_frac_unshared = matched_lfrac_dem;
                h.comp_n_shared_stronger = 0.0;
                h.comp_score_gap = 20.0;
                h.local_pi = static_cast<int32_t>(ai);
                // Shift-invariant initial composite ranking score (used before group-CV rescoring)
                h.rank_score = idf_dem + 2.0 * sec_idf_w + 5.0 * cos_use + 2.5 * lcos_log
                               + 4.0 * cp_wmean + 1.0 * all_cp_wmean + 0.5 * gauss_corr
                               + 0.5 * snr + 2.0 * ms1_cos + 2.0 * ms1_ms2 + 1.5 * ms1_ic + stag_bonus
                               - 1.5 * f_rt_disp - 2.0 * (h.frag_mad_ppm / ms2_tol_eff)
                               - 1.0 * h.frag_ppm_trace_std - 0.3 * lrmad
                               + 0.3 * x_nb + 1.5 * x_sc + 1.5 * std::max(0.0, x_coel)
                               + 1.0 * std::max(0.0, sec_cp_val);
                for (int64_t f = 0; f < std::min<int64_t>(nf, 12); ++f) {
                    h.frag_areas[f] = static_cast<float>((tot_dem > 0.0) ? f_area_dem[static_cast<size_t>(f)] : f_area_raw[static_cast<size_t>(f)]);
                }
                if (gate == nullptr || gate->promising(h, 2, gate_z)) page_rows.push_back(h);
            }
            }
            if (slices > 1) std::sort(page_rows.begin() + static_cast<std::ptrdiff_t>(first_row), page_rows.end(), [](const DiaPeakHit& a, const DiaPeakHit& b) { return a.peak_rank < b.peak_rank; });
            }
            if (!page_rows.empty()) {
                if (n_pages == 1) {
                    pages[0] = std::move(page_rows);
                } else {
                    pages[static_cast<size_t>(page)].assign(page_rows.begin(), page_rows.end());
                }
            }
        }
    }

    std::vector<DiaPeakHit> out;
    if (n_pages == 1) {
        out = std::move(pages.front());
    } else {
        size_t total = 0;
        for (const auto& rows : pages) total += rows.size();
        out.reserve(total);
        for (auto& rows : pages) {
            out.insert(out.end(), rows.begin(), rows.end());
            std::vector<DiaPeakHit>().swap(rows);
        }
    }

    // Strictly T/D-blind, order-invariant same-apex alias crowding per exact MS2 scan (apex_scan_idx).
    // Top-2 distinct-pair_id scores per bucket ensure exact score ties yield gap=0.0, is_dom=0.5 regardless of order.
    if (prec_pair_id != nullptr && !out.empty()) {
        int32_t max_b = -1;
        for (const auto& h : out) {
            if (h.apex_scan_idx >= 0) {
                const int32_t b = h.apex_scan_idx;
                if (b > max_b) max_b = b;
            }
        }
        if (max_b >= 0 && max_b < (1 << 22) && by_mobility) {
            // Of the same scan are only candidates that share a mobility: with overlapping slices, the slice that a candidate is in the middle of counts.
            struct Top { double first = -1e30, second = -1e30; int32_t pair = -1, count = 0; };
            const float half = 0.5f * slice_width;
            const int64_t across = static_cast<int64_t>((sd.mobility_hi - sd.mobility_lo) / half) + 3;
            std::vector<int32_t> place(static_cast<size_t>(max_b) + 1, 0);      // of a scan among those of the window
            for (int32_t t = 0; t < nws32; ++t) if (win_scans[t] <= max_b) place[static_cast<size_t>(win_scans[t])] = t;
            std::vector<Top> top(static_cast<size_t>(n_win_scans * across));
            const auto place_of = [&](const DiaPeakHit& h) noexcept {
                return static_cast<size_t>(place[static_cast<size_t>(h.apex_scan_idx)] * across + std::clamp<int64_t>(static_cast<int64_t>((h.mobility - sd.mobility_lo) / half) + 1, 1, across - 2));
            };
            const auto score_of = [&](const DiaPeakHit& h) noexcept {
                const double late = prec_pred_rt != nullptr && rt_sigma > 0.0 ? std::abs(static_cast<double>(h.rt_apex - prec_pred_rt[h.local_pi])) / rt_sigma : 0.0;
                return std::isfinite(late) ? h.rank_score - 1.027660372822083 * late : h.rank_score;
            };
            for (const auto& h : out) {
                const double s = score_of(h);
                const int32_t pp = prec_pair_id[h.local_pi];
                const size_t at = place_of(h);
                for (size_t k = at - 1; k <= at + 1; ++k) {
                    Top& t = top[k];
                    ++t.count;
                    if (t.pair == -1 || s > t.first) {
                        if (t.pair != -1 && t.pair != pp) t.second = std::max(t.second, t.first);
                        t.first = s; t.pair = pp;
                    } else if (pp != t.pair) {
                        t.second = std::max(t.second, s);
                    }
                }
            }
            for (auto& h : out) {
                const Top& t = top[place_of(h)];
                const double s = score_of(h), other = prec_pair_id[h.local_pi] == t.pair ? t.second : t.first;
                h.sa_gap = other > -1e29 ? std::clamp(s - other, -20.0, 20.0) : 0.0;
                h.sa_is_dom = other > -1e29 ? (s > other ? 1.0 : s < other ? 0.0 : 0.5) : 0.5;
                h.sa_log_cnt = std::log1p(static_cast<double>(t.count));
            }
        } else if (max_b >= 0 && max_b < (1 << 22)) {
            const size_t nb = static_cast<size_t>(max_b) + 1;
            std::vector<double> m1(nb, -1e30), m2(nb, -1e30);
            std::vector<int32_t> p1(nb, -1), cnt(nb, 0);
            const bool use_rt_sa = (prec_pred_rt != nullptr && rt_sigma > 0.0);
            auto eff_sc = [&](const DiaPeakHit& h) -> double {
                double s = h.rank_score;
                if (use_rt_sa) {
                    const double prt = static_cast<double>(prec_pred_rt[h.local_pi]);
                    if (std::isfinite(prt)) {
                        const double rz = std::abs(static_cast<double>(h.rt_apex) - prt) / rt_sigma;
                        s -= 1.027660372822083 * rz;  // exact ln(2) / Phi^{-1}(3/4) for MAD-scaled rt_sigma
                    }
                }
                return s;
            };
            for (const auto& h : out) {
                if (h.apex_scan_idx < 0) continue;
                const size_t b = static_cast<size_t>(h.apex_scan_idx);
                cnt[b] += 1;
                const double s = eff_sc(h);
                const int32_t pp = prec_pair_id[h.local_pi];
                if (p1[b] == -1 || s > m1[b]) {
                    if (p1[b] != -1 && p1[b] != pp && m1[b] > m2[b]) m2[b] = m1[b];
                    m1[b] = s;
                    p1[b] = pp;
                } else if (pp != p1[b] && s > m2[b]) {
                    m2[b] = s;
                }
            }
            for (auto& h : out) {
                if (h.apex_scan_idx < 0) continue;
                const size_t b = static_cast<size_t>(h.apex_scan_idx);
                const double s = eff_sc(h);
                const int32_t pp = prec_pair_id[h.local_pi];
                const double omax = (pp == p1[b]) ? m2[b] : m1[b];
                if (omax > -1e29) {
                    h.sa_gap = std::clamp(s - omax, -20.0, 20.0);
                    h.sa_is_dom = (s > omax) ? 1.0 : ((s < omax) ? 0.0 : 0.5);
                } else {
                    h.sa_gap = 0.0;
                    h.sa_is_dom = 0.5;
                }
                h.sa_log_cnt = std::log1p(static_cast<double>(cnt[b]));
            }
        }
    }

    // Joint chimeric NNLS fragment deconvolution (Lawson-Hanson) over co-eluting fragment-sharing peaks.
    // Strictly blind to target/decoy labels; excludes same pair_id to preserve exact Multi-Knockoff+ symmetry.
    (void)prec_pred_rt; (void)rt_sigma;
    if (run_nnls && prec_pair_id != nullptr && out.size() >= 2) {
        const size_t H = out.size();
        double med_dt = sd.med_dt;
        const double sig_rt_min = std::max(0.02, sig * med_dt);
        const double inv_4sig2 = 0.25 / (sig_rt_min * sig_rt_min);
        const double rt_rad_min = 2.5 * sig_rt_min;

        const bool use_rt_adj = (prec_pred_rt != nullptr && rt_sigma > 0.0);
        std::vector<double> adj_rank(H, 0.0);
        std::vector<double> rscores;
        rscores.reserve(H / 2);
        for (size_t i = 0; i < H; ++i) {
            double sc = out[i].rank_score;
            if (use_rt_adj) {
                const double rz = std::abs(static_cast<double>(out[i].rt_apex - prec_pred_rt[out[i].local_pi])) / rt_sigma;
                sc -= 1.027660372822083 * rz;  // exact ln(2) / Phi^{-1}(3/4) for MAD-scaled rt_sigma
            }
            adj_rank[i] = sc;
            if (out[i].all_n_matched >= 3.0) rscores.push_back(sc);
        }
        // Of all candidates, those far above the middle of the RT-adjusted rank_score compete (med + 1.5 * MAD); of promising ones, all.
        double comp_thr = -1e30;
        if (gate == nullptr && rscores.size() >= 20) {
            double med = dia_detail::median_inplace(rscores);
            for (double& v : rscores) v = std::abs(v - med);
            double mad = std::max(1e-3, 1.4826 * dia_detail::median_inplace(rscores));
            comp_thr = med + 1.5 * mad;
        }
        std::vector<int32_t> comp_hits;
        comp_hits.reserve(rscores.size() / 4 + 16);
        for (size_t i = 0; i < H; ++i) {
            if (out[i].all_n_matched >= 3.0 && adj_rank[i] >= comp_thr && out[i].xic_area > 0.0) {
                comp_hits.push_back(static_cast<int32_t>(i));
            }
        }
        if (!comp_hits.empty()) {
            // Partition the candidate set by mass cell, then by retention time.
            // A frequently shared transition can have matches across the full
            // gradient. Only its co-eluting interval can contribute to a peak.
            constexpr int CF_BINS = 20000;
            auto cf_bin = [](double m) noexcept -> int {
                return detail::clamp_bin(m * 10.0, CF_BINS);
            };
            struct CompFrag { double fmz; float rt; int32_t hit; };
            std::vector<int32_t> cf_off(static_cast<size_t>(CF_BINS + 1), 0);
            auto visit = [&](const auto& emit) {
                for (const int32_t i : comp_hits) {
                    const auto& ch = out[static_cast<size_t>(i)];
                    if (!std::isfinite(ch.rt_apex)) continue;
                    const int64_t fo = frag_offsets[ch.local_pi];
                    const int64_t nf = std::min<int64_t>(12, frag_offsets[ch.local_pi + 1] - fo);
                    for (int64_t f = 0; f < nf; ++f) {
                        if (ch.frag_areas[f] > 0.0f) emit(cf_bin(frag_mz[fo + f]), CompFrag{frag_mz[fo + f], ch.rt_apex, i});
                    }
                }
            };
            visit([&](int bin, CompFrag) { ++cf_off[static_cast<size_t>(bin + 1)]; });
            for (int b = 0; b < CF_BINS; ++b) cf_off[static_cast<size_t>(b + 1)] += cf_off[static_cast<size_t>(b)];
            std::vector<CompFrag> cfrags(static_cast<size_t>(cf_off.back()));
            {
                auto cursor = cf_off;
                visit([&](int bin, CompFrag s) { cfrags[static_cast<size_t>(cursor[static_cast<size_t>(bin)]++)] = s; });
            }
            for (int bin = 0; bin < CF_BINS; ++bin) {
                const auto start = cfrags.begin() + cf_off[static_cast<size_t>(bin)];
                const auto stop = cfrags.begin() + cf_off[static_cast<size_t>(bin + 1)];
                std::sort(start, stop, [](CompFrag a, CompFrag b) { return a.rt < b.rt; });
            }

            // Write cleaned areas into separate buffer so parallel reads of out[c].frag_areas are race-free!
            std::vector<std::array<float, 12>> clean_areas(H);
            std::vector<uint8_t> has_clean(H, 0);

#ifdef _OPENMP
            const int nt_n = n_threads > 0 ? n_threads : omp_get_max_threads();
            #pragma omp parallel num_threads(nt_n) if(nt_n > 1)
#endif
            {
                std::vector<int32_t> neigh;
                neigh.reserve(32);
                std::vector<double> A, b_vec, x_sol, x_sub, y_pos;
                A.reserve(1536); b_vec.reserve(144); x_sol.reserve(16);
                x_sub.reserve(16); y_pos.reserve(16);
                constexpr int MAX_K = 6;
                constexpr int NN_FRAG = 8;
                NnlsScratch solver;
                dia_detail::PeakNnls<MAX_K + 1, NN_FRAG> panel;
                double lib_norm[MAX_K + 1][12];
                double lib_mz_u[MAX_K + 1][12];
                int nf_u[MAX_K + 1];
                int32_t hit_u[MAX_K + 1];
                double rho[MAX_K + 1][MAX_K + 1];

#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 128)
#endif
                for (int64_t hi = 0; hi < static_cast<int64_t>(H); ++hi) {
                    auto& h = out[static_cast<size_t>(hi)];
                    if (h.xic_area <= 0.0) continue;
                    const int64_t fo_i = frag_offsets[h.local_pi];
                    const int nf_i = static_cast<int>(std::min<int64_t>(12, frag_offsets[h.local_pi + 1] - fo_i));
                    const int nf_ci = std::min(6, nf_i);
                    const int32_t pid_i = prec_pair_id[h.local_pi];
                    const double rt_i = static_cast<double>(h.rt_apex);
                    const double sc_i = adj_rank[static_cast<size_t>(hi)];

                    // Find co-eluting competitors sharing >= 1 observed fragment within ms2_tol
                    neigh.clear();
                    uint8_t frag_claimed[12] = {};
                    double best_comp_sc = -1e30;
                    for (int f = 0; f < nf_i; ++f) {
                        if (h.frag_areas[f] <= 0.0f) continue;
                        double fm = frag_mz[fo_i + f];
                        double tol = std::max(0.0015, fm * ms2_tol_ppm * 1e-6);
                        const double fm_lo = fm - tol, fm_hi = fm + tol;
                        const int last = cf_bin(fm_hi);
                        for (int bin = cf_bin(fm_lo); bin <= last; ++bin) {
                            const auto first = cfrags.begin() + cf_off[static_cast<size_t>(bin)];
                            const auto stop = cfrags.begin() + cf_off[static_cast<size_t>(bin + 1)];
                            // Compare the actual difference as in the exact test,
                            // not a rounded cutoff computed from the query.
                            auto it = std::lower_bound(first, stop, rt_i, [rt_rad_min](CompFrag s, double t) {
                                return t - static_cast<double>(s.rt) > rt_rad_min;
                            });
                            for (; it != stop; ++it) {
                                const double dr = static_cast<double>(it->rt) - rt_i;
                                if (!(std::abs(dr) <= rt_rad_min)) break;
                                if (it->fmz < fm_lo || it->fmz > fm_hi) continue;
                                const int32_t idx = it->hit;
                                if (idx == hi || prec_pair_id[out[static_cast<size_t>(idx)].local_pi] == pid_i) continue;
                                if (by_mobility && mobility_sigma > 0.0 && !(std::abs(static_cast<double>(out[static_cast<size_t>(idx)].mobility - h.mobility)) <= 3.0 * mobility_sigma)) continue;
                                neigh.push_back(idx);
                                const double score = adj_rank[static_cast<size_t>(idx)];
                                if (score > best_comp_sc) best_comp_sc = score;
                                if (score > sc_i) frag_claimed[f] = 1;
                            }
                        }
                    }

                    // Normalize peak i's library linear profile
                    double lsum_i = 0.0, csum_i = 0.0;
                    y_pos.clear();
                    for (int f = 0; f < nf_i; ++f) {
                        double lv = std::max(0.0, static_cast<double>(frag_int[fo_i + f]));
                        lib_norm[0][f] = lv;
                        lib_mz_u[0][f] = frag_mz[fo_i + f];
                        lsum_i += lv;
                        if (f < nf_ci) csum_i += lv;
                        if (h.frag_areas[f] > 0.0f) y_pos.push_back(static_cast<double>(h.frag_areas[f]));
                    }
                    if (lsum_i <= 0.0 || y_pos.empty()) continue;
                    // Strictly T/D-blind fragment-level competition features (over core transitions)
                    int n_unsh = 0, n_sh_str = 0;
                    double f_unsh = 0.0;
                    for (int f = 0; f < nf_ci; ++f) {
                        if (h.frag_areas[f] <= 0.0f) continue;
                        if (frag_claimed[f]) {
                            ++n_sh_str;
                        } else {
                            ++n_unsh;
                            if (csum_i > 0.0) f_unsh += lib_norm[0][f] / csum_i;
                        }
                    }
                    h.comp_n_unshared = static_cast<double>(n_unsh);
                    h.comp_frac_unshared = f_unsh;
                    h.comp_n_shared_stronger = static_cast<double>(n_sh_str);
                    h.comp_score_gap = (best_comp_sc > -1e29) ? std::clamp(sc_i - best_comp_sc, -20.0, 20.0) : 20.0;

                    for (int f = 0; f < nf_i; ++f) lib_norm[0][f] /= lsum_i;
                    double y_scale = dia_detail::median_inplace(y_pos);

                    if (neigh.empty()) {
                        double bb = 0.0, ab = 0.0, aa = 0.0;
                        for (int f = 0; f < nf_i; ++f) {
                            double yv = static_cast<double>(h.frag_areas[f]);
                            double wr = 1.0 / std::sqrt(std::max({yv, y_scale * 0.01, 1e-6}));
                            double av = wr * lib_norm[0][f];
                            double bv = wr * yv;
                            bb += bv * bv; ab += av * bv; aa += av * av;
                        }
                        double r2 = (bb > 1e-18 && aa > 1e-18) ? std::clamp((ab * ab) / (aa * bb), 0.0, 1.0) : 0.0;
                        h.nnls_r2_gain = r2;
                        continue;
                    }

                    // Deduplicate and sort competitors deterministically by (-adj_rank, prec_idx, peak_rank)
                    std::sort(neigh.begin(), neigh.end());
                    neigh.erase(std::unique(neigh.begin(), neigh.end()), neigh.end());
                    const int n_found = static_cast<int>(neigh.size());
                    std::sort(neigh.begin(), neigh.end(), [&](int32_t a, int32_t b) {
                        double sa = adj_rank[static_cast<size_t>(a)];
                        double sb = adj_rank[static_cast<size_t>(b)];
                        if (sa != sb) return sa > sb;
                        const auto& ha = out[static_cast<size_t>(a)];
                        const auto& hb = out[static_cast<size_t>(b)];
                        if (ha.prec_idx != hb.prec_idx) return ha.prec_idx < hb.prec_idx;
                        return ha.peak_rank < hb.peak_rank;
                    });
                    const int K = std::min(n_found, MAX_K);
                    const int n_col = 1 + K;
                    const int nf_nn_i = std::min(nf_i, NN_FRAG);
                    hit_u[0] = static_cast<int32_t>(hi);
                    nf_u[0] = nf_nn_i;
                    int m_rows = nf_nn_i;
                    for (int k = 0; k < K; ++k) {
                        int32_t ci = neigh[static_cast<size_t>(k)];
                        hit_u[k + 1] = ci;
                        int64_t fo_c = frag_offsets[out[static_cast<size_t>(ci)].local_pi];
                        int nf_c = static_cast<int>(std::min<int64_t>(NN_FRAG, frag_offsets[out[static_cast<size_t>(ci)].local_pi + 1] - fo_c));
                        nf_u[k + 1] = nf_c;
                        m_rows += nf_c;
                        double ls = 0.0;
                        for (int f = 0; f < nf_c; ++f) {
                            double lv = std::max(0.0, static_cast<double>(frag_int[fo_c + f]));
                            lib_norm[k + 1][f] = lv;
                            lib_mz_u[k + 1][f] = frag_mz[fo_c + f];
                            ls += lv;
                        }
                        if (ls > 0.0) for (int f = 0; f < nf_c; ++f) lib_norm[k + 1][f] /= ls;
                    }
                    for (int a = 0; a < n_col; ++a) {
                        rho[a][a] = 1.0;
                        double ra = static_cast<double>(out[static_cast<size_t>(hit_u[a])].rt_apex);
                        for (int b = a + 1; b < n_col; ++b) {
                            double dr = ra - static_cast<double>(out[static_cast<size_t>(hit_u[b])].rt_apex);
                            double rv = std::exp(-dr * dr * inv_4sig2);
                            if (by_mobility && mobility_sigma > 0.0) {
                                const double dm = static_cast<double>(out[static_cast<size_t>(hit_u[a])].mobility - out[static_cast<size_t>(hit_u[b])].mobility) / mobility_sigma;
                                rv *= std::exp(-0.25 * dm * dm);
                            }
                            rho[a][b] = rv; rho[b][a] = rv;
                        }
                    }

                    A.assign(static_cast<size_t>(m_rows * n_col), 0.0);
                    b_vec.assign(static_cast<size_t>(m_rows), 0.0);
                    int r_cur = 0;
                    double b_norm2 = 0.0;
                    for (int k = 0; k < n_col; ++k) {
                        const auto& hk = out[static_cast<size_t>(hit_u[k])];
                        for (int f = 0; f < nf_u[k]; ++f) {
                            double fm = lib_mz_u[k][f];
                            double tol = std::max(0.0015, fm * ms2_tol_ppm * 1e-6);
                            double yv = hk.frag_areas[f];
                            double wr = 1.0 / std::sqrt(std::max({yv, y_scale * 0.01, 1e-6}));
                            double bv = wr * yv;
                            b_vec[static_cast<size_t>(r_cur)] = bv;
                            b_norm2 += bv * bv;
                            for (int l = 0; l < n_col; ++l) {
                                if (l == k) {
                                    A[static_cast<size_t>(r_cur * n_col + l)] = wr * lib_norm[k][f];
                                } else {
                                    double sum_l = 0.0;
                                    for (int fl = 0; fl < nf_u[l]; ++fl) {
                                        if (std::abs(lib_mz_u[l][fl] - fm) <= tol) sum_l += lib_norm[l][fl];
                                    }
                                    if (sum_l > 0.0) A[static_cast<size_t>(r_cur * n_col + l)] = wr * rho[k][l] * sum_l;
                                }
                            }
                            ++r_cur;
                        }
                    }
                    if (b_norm2 <= 1e-24) continue;
                    const double b_norm = std::sqrt(b_norm2);
                    const double inv_bn = 1.0 / b_norm;
                    for (double& v : b_vec) v *= inv_bn;
                    // Solve min ||A (x * inv_bn) - (b * inv_bn)||^2
                    bool conv = false;
                    int n_it = 0;
                    panel.build(A.data(), b_vec.data(), m_rows, n_col);
                    solver.solve(panel, n_col, x_sol, conv, n_it);
                    if (!conv) continue;
                    // When x_sol[0] == 0, reduced NNLS without col 0 has identical solution (exact shortcut!)
                    bool conv_s = false;
                    if (x_sol[0] > 1e-12) {
                        panel.first = 1;
                        int n_its = 0;
                        solver.solve(panel, K, x_sub, conv_s, n_its);
                    }

                    double bi2 = 0.0, rss_w = 0.0, rss_wo = 0.0;
                    double ab_alone = 0.0, aa_alone = 0.0;
                    for (int r = 0; r < nf_nn_i; ++r) {
                        double bv = b_vec[static_cast<size_t>(r)];
                        double a0 = A[static_cast<size_t>(r * n_col)];
                        bi2 += bv * bv; ab_alone += a0 * bv; aa_alone += a0 * a0;
                        double pw = 0.0, pwo = 0.0;
                        for (int l = 0; l < n_col; ++l) pw += A[static_cast<size_t>(r * n_col + l)] * x_sol[static_cast<size_t>(l)];
                        if (conv_s) {
                            for (int k = 0; k < K; ++k) pwo += A[static_cast<size_t>(r * n_col + k + 1)] * x_sub[static_cast<size_t>(k)];
                        } else {
                            pwo = pw - a0 * x_sol[0];
                        }
                        double rw = bv - pw, rwo = bv - pwo;
                        rss_w += rw * rw; rss_wo += rwo * rwo;
                    }
                    const double a_alone = (aa_alone > 1e-18) ? std::max(0.0, ab_alone / aa_alone) : 0.0;
                    const double r2_gain = (bi2 > 1e-18) ? std::clamp((rss_wo - rss_w) / bi2, 0.0, 1.0) : 0.0;
                    const double nfrac = (a_alone > 1e-12) ? std::clamp(x_sol[0] / a_alone, 0.0, 2.0) : 0.0;

                    // Residual-subtracted clean fragment areas for peak i (un-scale x by b_norm)
                    double sum_orig = 0.0, sum_clean = 0.0, dot_c = 0.0, ln_c = 0.0;
                    std::array<float, 12> yc = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                    for (int f = 0; f < nf_i; ++f) {
                        double fm = lib_mz_u[0][f];
                        double tol = std::max(0.0015, fm * ms2_tol_ppm * 1e-6);
                        double yv = static_cast<double>(h.frag_areas[f]);
                        double interf = 0.0;
                        for (int l = 1; l < n_col; ++l) {
                            double xl = x_sol[static_cast<size_t>(l)] * b_norm;
                            if (xl <= 0.0) continue;
                            for (int fl = 0; fl < nf_u[l]; ++fl) {
                                if (std::abs(lib_mz_u[l][fl] - fm) <= tol) interf += rho[0][l] * lib_norm[l][fl] * xl;
                            }
                        }
                        double cv = std::max(0.0, yv - interf);
                        yc[static_cast<size_t>(f)] = static_cast<float>(cv);
                        sum_orig += yv;
                        sum_clean += cv;
                        double wf = std::sqrt(lib_norm[0][f]);
                        dot_c += wf * std::sqrt(cv);
                        ln_c += lib_norm[0][f];
                    }
                    h.nnls_frac = nfrac;
                    h.nnls_cos = (sum_clean > 0.0 && ln_c > 0.0) ? std::clamp(dot_c / std::sqrt(sum_clean * ln_c), 0.0, 1.0) : 0.0;
                    h.nnls_interf_frac = (sum_orig > 1e-12) ? std::clamp((sum_orig - sum_clean) / sum_orig, 0.0, 1.0) : 0.0;
                    h.nnls_r2_gain = r2_gain;
                    h.nnls_n_comp = std::log1p(static_cast<double>(n_found));
                    if (sum_clean > 0.0) {
                        clean_areas[static_cast<size_t>(hi)] = yc;
                        has_clean[static_cast<size_t>(hi)] = 1;
                    }
                }
            }
            for (size_t i = 0; i < H; ++i) {
                if (has_clean[i]) {
                    for (int f = 0; f < 12; ++f) out[i].frag_areas[f] = clean_areas[i][static_cast<size_t>(f)];
                }
            }
        }
    }

    return out;
}

inline std::vector<DiaPeakHit> score_dia_window_indexed(
    const SpectraRun& run,
    const int32_t* win_scans,
    int64_t n_win_scans,
    const int8_t* win_parity,
    const MzInvertedIndex& ms1_idx,
    int64_t n_prec,
    const int32_t* prec_global_idx,
    const double* prec_mz,
    const int32_t* prec_charge,
    const float* rt_lo,
    const float* rt_hi,
    const int64_t* frag_offsets,
    const double* frag_mz,
    const float* frag_int,
    double ms2_tol_ppm,
    double ms2_shift_ppm,
    double ms1_tol_ppm,
    double ms1_shift_ppm,
    double sigma_scans,
    int top_p,
    int n_threads = 0,
    double raw_pick_mix = 0.25,
    const int32_t* prec_pair_id = nullptr,
    const char* seq_buf = nullptr,
    const int32_t* seq_off = nullptr,
    const uint8_t* use_xby = nullptr,
    bool run_nnls = true,
    const float* prec_pred_rt = nullptr,
    double rt_sigma = 0.0,
    int min_frag_hits = 3,
    double ms2_sig_ppm = 2.0
) {
    DiaStripCache sd = build_dia_strip_cache(run, win_scans, n_win_scans, win_parity, ms1_idx);
    return score_dia_strip_cached(
        sd, ms1_idx, n_prec, prec_global_idx, prec_mz, prec_charge,
        rt_lo, rt_hi, frag_offsets, frag_mz, frag_int,
        ms2_tol_ppm, ms2_shift_ppm, ms1_tol_ppm, ms1_shift_ppm,
        sigma_scans, top_p, n_threads, raw_pick_mix,
        prec_pair_id, seq_buf, seq_off, use_xby, run_nnls,
        prec_pred_rt, rt_sigma, min_frag_hits, ms2_sig_ppm, false
    );
}

// Score all cached DIA strips in one C++ call, returning compact packed chunks in deterministic strip order.
// Parallelizes across strips (sorted by descending workload) when n_active >= nt for L2/L3 cache locality
// and zero inner-strip OpenMP barrier overhead; 1t == Nt bit-identical.
inline std::vector<PackedDiaHits> score_dia_all_strips_packed(
    const DiaRunIndex& ridx,
    const int64_t* strip_prec_off,
    const int32_t* strip_prec_ids,
    const double* lib_prec_mz,
    const int32_t* lib_prec_charge,
    const float* lib_rt_lo,
    const float* lib_rt_hi,
    const int64_t* lib_frag_off,
    const double* lib_frag_mz,
    const float* lib_frag_int,
    double ms2_tol_ppm,
    double ms2_shift_ppm,
    double ms1_tol_ppm,
    double ms1_shift_ppm,
    double sigma_scans,
    int top_p,
    int n_threads,
    double raw_pick_mix,
    const int32_t* lib_pair_id,
    const char* seq_buf,
    const int32_t* seq_off,
    const uint8_t* lib_use_xby,
    bool run_nnls,
    const float* lib_pred_rt,
    double rt_sigma,
    int min_frag_hits,
    double ms1_sig_ppm,
    double ms2_sig_ppm,
    const float* lib_mobility_lo = nullptr,
    const float* lib_mobility_hi = nullptr,
    double mobility_sigma = 0.0,
    double mobility_slice = 0.0,
    const CandidateGate* gate = nullptr
) {
    const size_t ns = ridx.strips.size();
    std::vector<PackedDiaHits> chunks(ns);
    if (ns == 0) return chunks;
    std::vector<std::pair<int64_t, size_t>> order;
    order.reserve(ns);
    for (size_t wi = 0; wi < ns; ++wi) {
        int64_t cnt = strip_prec_off[wi + 1] - strip_prec_off[wi];
        if (cnt > 0 && ridx.strips[wi].n_win_scans >= 3) {
            order.emplace_back(cnt, wi);
        }
    }
    if (order.empty()) return chunks;
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    if (nt <= 0) nt = 1;
#endif
    const bool par_strips = (ridx.run == nullptr && static_cast<int>(order.size()) >= 2 * nt && nt > 1);
    const int inner_nt = par_strips ? 1 : nt;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1) if(par_strips)
#else
    (void)par_strips;
#endif
    for (int64_t oi = 0; oi < static_cast<int64_t>(order.size()); ++oi) {
        size_t wi = order[static_cast<size_t>(oi)].second;
        int64_t s0 = strip_prec_off[wi];
        int64_t cnt = strip_prec_off[wi + 1] - s0;
        const DiaStripCache now = ridx.run != nullptr ? ridx.strip(wi, inner_nt) : DiaStripCache{};
        const DiaStripCache& strip = ridx.run != nullptr ? now : ridx.strips[wi];
        std::vector<DiaPeakHit> hits = score_dia_strip_cached(
            strip, ridx.ms1_idx, cnt, strip_prec_ids + s0,
            lib_prec_mz, lib_prec_charge, lib_rt_lo, lib_rt_hi,
            lib_frag_off, lib_frag_mz, lib_frag_int,
            ms2_tol_ppm, ms2_shift_ppm, ms1_tol_ppm, ms1_shift_ppm,
            sigma_scans, top_p, inner_nt, raw_pick_mix,
            lib_pair_id, seq_buf, seq_off, lib_use_xby, run_nnls,
            lib_pred_rt, rt_sigma, min_frag_hits, ms2_sig_ppm, true, lib_mobility_lo, lib_mobility_hi, mobility_sigma, mobility_slice, gate
        );
        if (!hits.empty()) {
            chunks[wi] = pack_dia_hits_vec(hits, ms2_tol_ppm, ms1_sig_ppm, strip.ms2_idx.has_mobility, inner_nt);
        }
    }
    return chunks;
}

// Backwards-compatible wrapper building a temporary MS1 index when called standalone.
inline MzInvertedIndex build_ms1_inverted_index(
    const SpectraRun& run,
    const int32_t* ms1_scans,
    int64_t n_ms1_scans,
    int n_threads
) {
    if (n_ms1_scans <= 0) {
        return build_mz_inverted_index(run, ms1_scans, 0);
    }
    auto rt_less = [](float a, float b) noexcept {
        const bool na = std::isnan(a), nb = std::isnan(b);
        if (na != nb) return !na;
        return a < b;
    };
    bool sorted = true;
    for (int64_t t = 0; t < n_ms1_scans; ++t) {
        const int32_t s = ms1_scans[t];
        if (s < 0 || static_cast<int64_t>(s) >= run.n_spectra) {
            throw std::out_of_range("MS1 scan index out of range");
        }
        if (t > 0 && rt_less(run.rt_min[static_cast<size_t>(s)], run.rt_min[static_cast<size_t>(ms1_scans[t - 1])])) {
            sorted = false;
        }
    }
    if (sorted) {
        return build_mz_inverted_index(run, ms1_scans, n_ms1_scans, n_threads);
    }
    std::vector<int32_t> ord(ms1_scans, ms1_scans + n_ms1_scans);
    std::stable_sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
        return rt_less(run.rt_min[static_cast<size_t>(a)], run.rt_min[static_cast<size_t>(b)]);
    });
    return build_mz_inverted_index(run, ord.data(), n_ms1_scans, n_threads);
}

inline std::vector<DiaPeakHit> score_dia_window(
    const SpectraRun& run,
    const int32_t* win_scans,
    int64_t n_win_scans,
    const int32_t* ms1_scans,
    int64_t n_ms1_scans,
    int64_t n_prec,
    const int32_t* prec_global_idx,
    const double* prec_mz,
    const int32_t* prec_charge,
    const float* rt_lo,
    const float* rt_hi,
    const int64_t* frag_offsets,
    const double* frag_mz,
    const float* frag_int,
    double ms2_tol_ppm,
    double ms2_shift_ppm,
    double ms1_tol_ppm,
    double ms1_shift_ppm,
    double sigma_scans,
    int top_p,
    int n_threads = 0,
    const int8_t* win_parity = nullptr,
    double raw_pick_mix = 0.0
) {
    MzInvertedIndex ms1_idx = build_ms1_inverted_index(run, ms1_scans, n_ms1_scans);
    return score_dia_window_indexed(
        run, win_scans, n_win_scans, win_parity, ms1_idx, n_prec,
        prec_global_idx, prec_mz, prec_charge, rt_lo, rt_hi,
        frag_offsets, frag_mz, frag_int,
        ms2_tol_ppm, ms2_shift_ppm, ms1_tol_ppm, ms1_shift_ppm,
        sigma_scans, top_p, n_threads, raw_pick_mix
    );
}


// Deterministic 64-block OpenMP damped Newton-IRLS for L2-regularized logistic regression.
// Reads contiguous X_base (N x d_b) and X_dyn (N x d_d) indirectly via idx (length n_fit) with zero copies.
// Fixed-block reduction in ascending block order guarantees 1t == Nt bit-identical output!
struct IrlsResult {
    std::vector<double> theta; // length d_b + d_d + 1 (last is intercept)
    bool converged = false;
    int n_iter = 0;
};

namespace irls_detail {

// out[k] = bias + the products of row k with th, added in the order of the columns; four rows side by side.
CUPELLA_IRLS_CLONES inline void linear_scores(const double* __restrict Z, int64_t da, const double* __restrict th, double bias, int64_t first, int64_t last, double* __restrict out) noexcept {
    int64_t k = first;
    for (; k + 4 <= last; k += 4) {
        const double *a = Z + k * da, *b = a + da, *c = b + da, *d = c + da;
        double za = bias, zb = bias, zc = bias, zd = bias;
        for (int64_t j = 0; j < da; ++j) { za += a[j] * th[j]; zb += b[j] * th[j]; zc += c[j] * th[j]; zd += d[j] * th[j]; }
        out[k] = za; out[k + 1] = zb; out[k + 2] = zc; out[k + 3] = zd;
    }
    for (; k < last; ++k) {
        const double* a = Z + k * da;
        double za = bias;
        for (int64_t j = 0; j < da; ++j) za += a[j] * th[j];
        out[k] = za;
    }
}

// g += sum of e[k] z_k over the given rows, in their order; the last entry takes the sum of e.
CUPELLA_IRLS_CLONES inline void add_gradient(const double* __restrict Z, int64_t da, int64_t first, int64_t n, const double* __restrict e, double* __restrict g) noexcept {
    int64_t k = 0;
    for (; k + 4 <= n; k += 4) {
        const double *a = Z + (first + k) * da, *b = a + da, *c = b + da, *d = c + da;
        const double ea = e[k], eb = e[k + 1], ec = e[k + 2], ed = e[k + 3];
        for (int64_t i = 0; i < da; ++i) g[i] = g[i] + ea * a[i] + eb * b[i] + ec * c[i] + ed * d[i];
    }
    for (; k < n; ++k) {
        const double* a = Z + (first + k) * da;
        for (int64_t i = 0; i < da; ++i) g[i] += e[k] * a[i];
    }
    for (k = 0; k < n; ++k) g[da] += e[k];
}

// Upper triangle of H += sum of w[k] z_k z_k' over the rows of the list, in their order; the last column belongs to the
// intercept. Row by row of H, so that a few rows of data and one of H are in use at a time.
CUPELLA_IRLS_CLONES inline void add_curvature(const double* __restrict Z, int64_t da, const int64_t* __restrict row, const double* __restrict w, int n, double* __restrict H) noexcept {
    const int64_t pu = da + 1;
    for (int64_t i = 0; i < da; ++i) {
        double* __restrict h = H + i * pu;
        int k = 0;
        for (; k + 4 <= n; k += 4) {
            const double *a = Z + row[k] * da, *b = Z + row[k + 1] * da, *c = Z + row[k + 2] * da, *d = Z + row[k + 3] * da;
            const double wa = w[k] * a[i], wb = w[k + 1] * b[i], wc = w[k + 2] * c[i], wd = w[k + 3] * d[i];
            for (int64_t j = i; j < da; ++j) h[j] = h[j] + wa * a[j] + wb * b[j] + wc * c[j] + wd * d[j];
            h[da] = h[da] + wa + wb + wc + wd;
        }
        for (; k < n; ++k) {
            const double* a = Z + row[k] * da;
            const double wa = w[k] * a[i];
            for (int64_t j = i; j < da; ++j) h[j] += wa * a[j];
            h[da] += wa;
        }
    }
    for (int k = 0; k < n; ++k) H[da * pu + da] += w[k];
}

} // namespace irls_detail

inline IrlsResult fit_l2_logistic_irls_indexed(
    const float* X_base, int64_t d_b,
    const float* X_dyn, int64_t d_d,
    const int32_t* idx, int64_t n_fit,
    const float* y,
    const double* mu,
    const double* inv_sd,
    double lam,
    const double* theta0,
    int max_iter = 20,
    int n_threads = 0,
    double neg_weight = 1.0
) {
    const int64_t d = d_b + d_d;
    const int64_t p_full = d + 1;
    IrlsResult res;
    res.theta.assign(static_cast<size_t>(p_full), 0.0);
    if (theta0 != nullptr) {
        for (int64_t j = 0; j < p_full; ++j) res.theta[static_cast<size_t>(j)] = theta0[j];
    }
    if (n_fit <= 0 || d <= 0) { res.converged = true; return res; }

    // Collect strictly active columns (inv_sd != 0) in their original order.
    std::vector<int32_t> act_b, act_d, act_full;
    act_b.reserve(static_cast<size_t>(d_b));
    act_d.reserve(static_cast<size_t>(d_d));
    act_full.reserve(static_cast<size_t>(d));
    for (int64_t j = 0; j < d_b; ++j) {
        if (inv_sd[j] != 0.0) { act_b.push_back(static_cast<int32_t>(j)); act_full.push_back(static_cast<int32_t>(j)); }
    }
    for (int64_t j = 0; j < d_d; ++j) {
        if (inv_sd[d_b + j] != 0.0) { act_d.push_back(static_cast<int32_t>(j)); act_full.push_back(static_cast<int32_t>(d_b + j)); }
    }
    const int64_t da = static_cast<int64_t>(act_full.size());
    if (da == 0) { res.converged = true; return res; }
    const int64_t pu = da + 1;

    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    (void)n_threads; (void)nt;
#endif
    const double nw = std::max(1e-6, neg_weight);
    double tot_w = 0.0;
    for (int64_t k = 0; k < n_fit; ++k) tot_w += (y[k] > 0.5f) ? 1.0 : nw;
    const double inv_n = 1.0 / std::max(1e-12, tot_w);
    const double reg_w = lam * inv_n;

    // Stream active feature spans in their original order. One tile of rows per
    // reduction block replaces a full n_fit-by-da copy of the design matrix.
    struct Span { const float* data; int64_t stride, first, next, mu_offset; };
    std::vector<Span> spans;
    auto add_spans = [&](const float* data, int64_t stride, int64_t m_off, const std::vector<int32_t>& active) {
        for (size_t i = 0; i < active.size();) {
            const int64_t first = active[i++];
            int64_t end = first + 1;
            while (i < active.size() && active[i] == end) { ++end; ++i; }
            spans.push_back({data, stride, first, end, m_off});
        }
    };
    add_spans(X_base, d_b, 0, act_b);
    add_spans(X_dyn, d_d, d_b, act_d);
    auto standardize = [&](int64_t k, double* __restrict__ dst) {
        const int64_t r = idx[k];
        for (const auto& s : spans) {
            const float* src = s.data + r * s.stride;
            for (int64_t j = s.first; j < s.next; ++j) {
                const int64_t jj = j + s.mu_offset;
                dst[j - s.first] = std::clamp((static_cast<double>(src[j]) - mu[jj]) * inv_sd[jj], -10.0, 10.0);
            }
            dst += s.next - s.first;
        }
    };
    std::vector<double> th_a(static_cast<size_t>(pu), 0.0);
    for (int64_t i = 0; i < da; ++i) th_a[static_cast<size_t>(i)] = res.theta[static_cast<size_t>(act_full[static_cast<size_t>(i)])];
    th_a[static_cast<size_t>(da)] = res.theta[static_cast<size_t>(d)];

    constexpr int N_BLK = 64;
    constexpr int64_t kRows = 32;
    std::vector<double> scratch(static_cast<size_t>(N_BLK) * static_cast<size_t>(kRows) * static_cast<size_t>(da));
    auto load_block = [&](int blk, int64_t first, int64_t rows) {
        double* tile = scratch.data() + static_cast<size_t>(blk) * static_cast<size_t>(kRows) * static_cast<size_t>(da);
        for (int64_t r = 0; r < rows; ++r) standardize(first + r, tile + r * da);
        return tile;
    };
    const size_t h_sz = static_cast<size_t>(pu * pu);
    std::vector<double> blk_loss(N_BLK, 0.0);
    std::vector<double> blk_g(static_cast<size_t>(N_BLK) * static_cast<size_t>(pu), 0.0);
    std::vector<double> blk_H(static_cast<size_t>(N_BLK) * h_sz, 0.0);
    std::vector<double> g(static_cast<size_t>(pu), 0.0);
    std::vector<double> H(h_sz, 0.0);
    std::vector<double> step(static_cast<size_t>(pu), 0.0);
    std::vector<double> cand(static_cast<size_t>(pu), 0.0);
    std::vector<double> aug(static_cast<size_t>(pu * (pu + 1)), 0.0);
    std::vector<double> z_now(static_cast<size_t>(n_fit)), z_cand(static_cast<size_t>(n_fit));     // scores at th_a and at the last candidate

    auto eval_loss = [&](const std::vector<double>& th) -> double {
        double reg_term = 0.0;
        for (int64_t j = 0; j < da; ++j) reg_term += th[static_cast<size_t>(j)] * th[static_cast<size_t>(j)];
        reg_term *= 0.5 * reg_w;
        const double bias = th[static_cast<size_t>(da)];
        const double* __restrict__ thp = th.data();
#ifdef _OPENMP
        #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1 && n_fit >= 4096)
#endif
        for (int blk = 0; blk < N_BLK; ++blk) {
            int64_t s0 = (n_fit * blk) / N_BLK;
            int64_t s1 = (n_fit * (blk + 1)) / N_BLK;
            double acc = 0.0;
            for (int64_t k = s0; k < s1; k += kRows) {
                const int64_t m = std::min(kRows, s1 - k);
                irls_detail::linear_scores(load_block(blk, k, m), da, thp, bias, 0, m, z_cand.data() + k);
            }
            for (int64_t k = s0; k < s1; ++k) {
                const double z = z_cand[static_cast<size_t>(k)];
                double sp = (z > 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
                double sw = (y[k] > 0.5f) ? 1.0 : nw;
                acc += sw * (sp - static_cast<double>(y[k]) * z);
            }
            blk_loss[static_cast<size_t>(blk)] = acc;
        }
        double tot = 0.0;
        for (int blk = 0; blk < N_BLK; ++blk) tot += blk_loss[static_cast<size_t>(blk)];
        return tot * inv_n + reg_term;
    };

    double loss = eval_loss(th_a);
    z_now.swap(z_cand);

    for (int it = 0; it < max_iter; ++it) {
        res.n_iter = it + 1;
#ifdef _OPENMP
        #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1 && n_fit >= 4096)
#endif
        for (int blk = 0; blk < N_BLK; ++blk) {
            int64_t s0 = (n_fit * blk) / N_BLK;
            int64_t s1 = (n_fit * (blk + 1)) / N_BLK;
            double* __restrict__ lg = blk_g.data() + static_cast<size_t>(blk) * static_cast<size_t>(pu);
            double* __restrict__ lH = blk_H.data() + static_cast<size_t>(blk) * h_sz;
            std::fill(lg, lg + pu, 0.0);
            std::fill(lH, lH + h_sz, 0.0);
            for (int64_t k0 = s0; k0 < s1; k0 += kRows) {
                const int64_t m = std::min(kRows, s1 - k0);
                std::array<double, kRows> diff, weight;
                std::array<int64_t, kRows> row;
                int n_curved = 0;
                for (int64_t k = k0; k < k0 + m; ++k) {
                    const double z = z_now[static_cast<size_t>(k)];
                    double pr;
                    if (z >= 0.0) { double e = std::exp(-z); pr = 1.0 / (1.0 + e); }
                    else { double e = std::exp(z); pr = e / (1.0 + e); }
                    const double sw = (y[k] > 0.5f) ? 1.0 : nw;
                    diff[static_cast<size_t>(k - k0)] = sw * (pr - static_cast<double>(y[k]));
                    const double w = sw * pr * (1.0 - pr);
                    if (w > 1e-5) { row[static_cast<size_t>(n_curved)] = k - k0; weight[static_cast<size_t>(n_curved++)] = w; }
                }
                const double* zp = load_block(blk, k0, m);
                irls_detail::add_gradient(zp, da, 0, m, diff.data(), lg);
                irls_detail::add_curvature(zp, da, row.data(), weight.data(), n_curved, lH);
            }
        }
        std::fill(g.begin(), g.end(), 0.0);
        for (int blk = 0; blk < N_BLK; ++blk) {
            const double* lg = blk_g.data() + static_cast<size_t>(blk) * static_cast<size_t>(pu);
            for (int64_t i = 0; i < pu; ++i) g[static_cast<size_t>(i)] += lg[i];
        }
#ifdef _OPENMP
        #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1 && n_fit >= 4096)
#endif
        for (int64_t i = 0; i < pu; ++i) {
            double* const h = H.data() + static_cast<size_t>(i * pu);
            std::fill(h, h + pu, 0.0);
            for (int blk = 0; blk < N_BLK; ++blk) {
                const double* lH = blk_H.data() + static_cast<size_t>(blk) * h_sz + static_cast<size_t>(i * pu);
                for (int64_t q = i; q < pu; ++q) h[q] += lH[q];
            }
        }
        double gmax = 0.0;
        for (int64_t i = 0; i < da; ++i) {
            g[static_cast<size_t>(i)] = g[static_cast<size_t>(i)] * inv_n + reg_w * th_a[static_cast<size_t>(i)];
            gmax = std::max(gmax, std::abs(g[static_cast<size_t>(i)]));
        }
        g[static_cast<size_t>(da)] *= inv_n;
        gmax = std::max(gmax, std::abs(g[static_cast<size_t>(da)]));
        if (gmax < 1e-7) { res.converged = true; break; }

        for (int64_t i = 0; i < pu; ++i) {
            for (int64_t j = i; j < pu; ++j) {
                double hv = H[static_cast<size_t>(i * pu + j)] * inv_n;
                H[static_cast<size_t>(i * pu + j)] = hv;
                H[static_cast<size_t>(j * pu + i)] = hv;
            }
            H[static_cast<size_t>(i * pu + i)] += (i < da) ? reg_w : 1e-10;
        }
        auto solve_sys = [&](double damp) -> bool {
            for (int64_t i = 0; i < pu; ++i) {
                for (int64_t j = 0; j < pu; ++j) {
                    aug[static_cast<size_t>(i * (pu + 1) + j)] = H[static_cast<size_t>(i * pu + j)] + (i == j ? damp : 0.0);
                }
                aug[static_cast<size_t>(i * (pu + 1) + pu)] = -g[static_cast<size_t>(i)];
            }
            for (int64_t i = 0; i < pu; ++i) {
                int64_t piv = i;
                double best = std::abs(aug[static_cast<size_t>(i * (pu + 1) + i)]);
                for (int64_t r = i + 1; r < pu; ++r) {
                    double v = std::abs(aug[static_cast<size_t>(r * (pu + 1) + i)]);
                    if (v > best) { best = v; piv = r; }
                }
                if (best <= 1e-30) return false;
                if (piv != i) {
                    for (int64_t c = i; c <= pu; ++c) {
                        std::swap(aug[static_cast<size_t>(i * (pu + 1) + c)], aug[static_cast<size_t>(piv * (pu + 1) + c)]);
                    }
                }
                double diag = aug[static_cast<size_t>(i * (pu + 1) + i)];
                for (int64_t r = i + 1; r < pu; ++r) {
                    double fac = aug[static_cast<size_t>(r * (pu + 1) + i)] / diag;
                    for (int64_t c = i; c <= pu; ++c) {
                        aug[static_cast<size_t>(r * (pu + 1) + c)] -= fac * aug[static_cast<size_t>(i * (pu + 1) + c)];
                    }
                }
            }
            for (int64_t i = pu - 1; i >= 0; --i) {
                double sum = aug[static_cast<size_t>(i * (pu + 1) + pu)];
                for (int64_t c = i + 1; c < pu; ++c) sum -= aug[static_cast<size_t>(i * (pu + 1) + c)] * step[static_cast<size_t>(c)];
                step[static_cast<size_t>(i)] = sum / aug[static_cast<size_t>(i * (pu + 1) + i)];
            }
            return true;
        };
        if (!solve_sys(0.0) && !solve_sys(1e-4) && !solve_sys(1e-2)) break;

        double slope = 0.0;
        for (int64_t i = 0; i < pu; ++i) slope += g[static_cast<size_t>(i)] * step[static_cast<size_t>(i)];
        if (slope >= 0.0) {
            slope = 0.0;
            for (int64_t i = 0; i < pu; ++i) { step[static_cast<size_t>(i)] = -g[static_cast<size_t>(i)]; slope -= g[static_cast<size_t>(i)] * g[static_cast<size_t>(i)]; }
        }
        double alpha = 1.0;
        double new_loss = loss;
        bool accepted = false;
        for (int ls = 0; ls < 12; ++ls) {
            for (int64_t i = 0; i < pu; ++i) cand[static_cast<size_t>(i)] = th_a[static_cast<size_t>(i)] + alpha * step[static_cast<size_t>(i)];
            double cl = eval_loss(cand);
            if (cl <= loss + 1e-4 * alpha * slope) {
                th_a = cand;
                z_now.swap(z_cand);
                new_loss = cl;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;
        if (std::abs(loss - new_loss) < 1e-11) { res.converged = true; break; }
        loss = new_loss;
    }
    for (int64_t i = 0; i < da; ++i) res.theta[static_cast<size_t>(act_full[static_cast<size_t>(i)])] = th_a[static_cast<size_t>(i)];
    res.theta[static_cast<size_t>(d)] = th_a[static_cast<size_t>(da)];
    return res;
}

inline std::vector<double> score_linear_indexed(
    const float* X_base, int64_t d_b,
    const float* X_dyn, int64_t d_d,
    const int32_t* idx, int64_t n_eval,
    const double* mu,
    const double* inv_sd,
    const double* theta,
    int n_threads = 0
) {
    const int64_t d = d_b + d_d;
    std::vector<double> out(static_cast<size_t>(n_eval), 0.0);
    if (n_eval <= 0) return out;
    const double bias = theta[d];
#ifdef _OPENMP
    #pragma omp parallel for num_threads(n_threads > 0 ? n_threads : omp_get_max_threads()) schedule(static)
#else
    (void)n_threads;
#endif
    for (int64_t k = 0; k < n_eval; ++k) {
        int64_t r = idx[k];
        const float* xb = X_base + r * d_b;
        const float* xd = X_dyn + r * d_d;
        double z = bias;
        for (int64_t j = 0; j < d_b; ++j) {
            if (inv_sd[j] == 0.0) continue;
            double v = std::clamp((static_cast<double>(xb[j]) - mu[j]) * inv_sd[j], -10.0, 10.0);
            z += v * theta[j];
        }
        for (int64_t j = 0; j < d_d; ++j) {
            int64_t jj = d_b + j;
            if (inv_sd[jj] == 0.0) continue;
            double v = std::clamp((static_cast<double>(xd[j]) - mu[jj]) * inv_sd[jj], -10.0, 10.0);
            z += v * theta[jj];
        }
        out[static_cast<size_t>(k)] = z;
    }
    return out;
}

// Strictly interior-permutation-invariant RT features per target precursor:
// [20 AA counts, length, log(length), cterm_is_R, charge, irt, irt^2] (26 columns).
inline constexpr size_t kRtColumns = 26;
inline void write_rt_features(std::string_view s, int32_t charge, double irt, double* row) noexcept {
    static constexpr int8_t AA_LUT[128] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1, 0,-1, 1, 2, 3, 4, 5, 6, 7,-1, 8, 9,10,11,-1,
        12,13,14,15,16,-1,17,18,-1,19,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::fill_n(row, 20, 0.0);
    const size_t L = s.size();
    for (size_t j = 0; j < L; ++j) {
        unsigned char c = static_cast<unsigned char>(s[j]);
        if (c < 128 && AA_LUT[c] >= 0) row[AA_LUT[c]] += 1.0;
    }
    row[20] = static_cast<double>(L);
    row[21] = std::log(static_cast<double>(std::max<size_t>(1, L)));
    row[22] = (L > 0 && s[L - 1] == 'R') ? 1.0 : 0.0;
    row[23] = static_cast<double>(charge);
    double iv = irt;
    row[24] = iv;
    row[25] = iv * iv;
}

// Sequence arena for on-demand retention rows. Charge and sequence bytes are exact,
// including peptides longer than a byte counter could represent. Only training subsets
// need a matrix. Prediction consumes one row at a time, in the original column order.
struct DiaRtRows {
    std::string letters;
    std::vector<size_t> offset;
    std::vector<int32_t> charge;
    std::vector<double> irt;

    DiaRtRows(const std::vector<std::string>& seq, const int32_t* z, const double* time)
        : offset(seq.size() + 1), charge(z, z + seq.size()), irt(time, time + seq.size()) {
        for (size_t i = 0; i < seq.size(); ++i) offset[i + 1] = offset[i] + seq[i].size();
        letters.reserve(offset.back());
        for (const auto& s : seq) letters += s;
    }

    void check(const int64_t* ids, size_t n) const {
        if (!ids) {
            if (n != charge.size()) throw std::invalid_argument("retention row count mismatch");
            return;
        }
        for (size_t i = 0; i < n; ++i)
            if (ids[i] < 0 || static_cast<size_t>(ids[i]) >= charge.size())
                throw std::out_of_range("retention row outside library");
    }

    void row(size_t i, double* out) const noexcept {
        const std::string_view sequence(letters.data() + offset[i], offset[i + 1] - offset[i]);
        write_rt_features(sequence, charge[i], irt[i], out);
    }
};

// Strictly T/D-blind greedy fragment-level peak competition per (run, isolation strip).
// Each (run, strip) bucket is completely independent, so parallelizing across buckets is
// 100% deterministic (1t == Nt bit-identical). Paired target & decoys share pair_id and
// never claim each other's fragments.
// Non-finite, non-positive, and bucket-overflowing fragment m/z values are skipped
// rather than inserted into the 0.01 Da hash map or counted as unclaimed.
inline void append_theoretical_by_ions(
    const std::string& raw_mod_seq,
    int prec_charge,
    bool default_carbam_c,
    std::vector<double>& out_mzs
) {
    out_mzs.clear();
    if (raw_mod_seq.empty()) return;
    // Strip optional DECOY_<r>_ prefix symmetrically so target and decoy modified sequences parse identically.
    size_t pos = 0;
    if (raw_mod_seq.rfind("DECOY_", 0) == 0) {
        size_t u = raw_mod_seq.find('_', 6);
        if (u != std::string::npos) pos = u + 1;
    }
    static constexpr double kProton = 1.007276466621;
    static constexpr double kWater  = 18.010564684;
    static constexpr double kCarbam = 57.021463735;
    static constexpr auto kAA = []() {
        std::array<double, 128> m{};
        m.fill(-1.0);
        m['G'] = 57.021463735;  m['A'] = 71.037113805;  m['S'] = 87.032028435;  m['P'] = 97.052763875;
        m['V'] = 99.068413945;  m['T'] = 101.047678505; m['C'] = 103.009184505; m['I'] = 113.084064015;
        m['L'] = 113.084064015; m['N'] = 114.042927470; m['D'] = 115.026943065; m['Q'] = 128.058577540;
        m['K'] = 128.094963050; m['E'] = 129.042593135; m['M'] = 131.040484645; m['H'] = 137.058911875;
        m['F'] = 147.068413945; m['R'] = 156.101111050; m['Y'] = 163.063328575; m['W'] = 186.079312980;
        return m;
    }();
    auto parse_tag = [](std::string_view tag, bool& is_carbam) -> double {
        is_carbam = false;
        if (tag == "UniMod:4" || tag == "UNIMOD:4" || tag == "Carbamidomethyl") { is_carbam = true; return kCarbam; }
        if (tag == "UniMod:35" || tag == "UNIMOD:35" || tag == "Oxidation") return 15.99491462;
        if (tag == "UniMod:21" || tag == "UNIMOD:21" || tag == "Phospho" || tag == "pAla") return 79.96633089;
        if (tag == "UniMod:1" || tag == "UNIMOD:1" || tag == "Acetyl") return 42.010564684;
        if (tag == "UniMod:7" || tag == "UNIMOD:7" || tag == "Deamidated") return 0.984015583;
        if (tag == "UniMod:27" || tag == "UNIMOD:27") return -18.010564684;
        if (tag == "UniMod:28" || tag == "UNIMOD:28") return -17.026549101;
        if (tag == "UniMod:26" || tag == "UNIMOD:26") return 39.99491462;
        if (!tag.empty() && (tag[0] == '+' || tag[0] == '-' || (tag[0] >= '0' && tag[0] <= '9'))) {
            char buf[64];
            size_t len = std::min(tag.size(), sizeof(buf) - 1);
            std::memcpy(buf, tag.data(), len);
            buf[len] = '\0';
            char* endp = nullptr;
            double v = std::strtod(buf, &endp);
            if (endp != buf && std::isfinite(v)) {
                if (std::abs(v - kCarbam) < 0.01) is_carbam = true;
                return v;
            }
        }
        return 0.0;
    };
    double res_m[128];
    int n_res = 0;
    double nterm_mod = 0.0;
    const size_t n_ch = raw_mod_seq.size();
    while (pos < n_ch) {
        char c = raw_mod_seq[pos];
        if (c == '_' || c == '-') { ++pos; continue; }
        if (c == '(' || c == '[') {
            char close = (c == '(') ? ')' : ']';
            size_t end = raw_mod_seq.find(close, pos + 1);
            if (end == std::string::npos) break;
            bool is_cb = false;
            double dm = parse_tag(std::string_view(raw_mod_seq.data() + pos + 1, end - pos - 1), is_cb);
            if (n_res == 0) nterm_mod += dm;
            else res_m[n_res - 1] += dm;
            pos = end + 1;
            continue;
        }
        unsigned char uc = static_cast<unsigned char>(c);
        if (uc < 128 && kAA[uc] > 0.0) {
            if (n_res >= 128) return;
            double m = kAA[uc];
            ++pos;
            bool tagged_carbam = false;
            while (pos < n_ch && (raw_mod_seq[pos] == '(' || raw_mod_seq[pos] == '[')) {
                char close = (raw_mod_seq[pos] == '(') ? ')' : ']';
                size_t end = raw_mod_seq.find(close, pos + 1);
                if (end == std::string::npos) { pos = n_ch; break; }
                bool is_cb = false;
                m += parse_tag(std::string_view(raw_mod_seq.data() + pos + 1, end - pos - 1), is_cb);
                if (is_cb) tagged_carbam = true;
                pos = end + 1;
            }
            if (c == 'C' && default_carbam_c && !tagged_carbam) m += kCarbam;
            res_m[n_res++] = m;
        } else {
            ++pos;
        }
    }
    if (n_res < 2) return;
    res_m[0] += nterm_mod;
    double tot = 0.0;
    for (int i = 0; i < n_res; ++i) tot += res_m[i];
    out_mzs.reserve(static_cast<size_t>(4 * (n_res - 1)));
    double pref = 0.0;
    for (int i = 0; i < n_res - 1; ++i) {
        pref += res_m[i];
        const double b1 = pref + kProton;
        const double b2 = (pref + 2.0 * kProton) * 0.5;
        const double y_neutral = (tot - pref) + kWater;
        const double y1 = y_neutral + kProton;
        const double y2 = (y_neutral + 2.0 * kProton) * 0.5;
        // Oxazolone CID/HCD backbone ions: b2..b_{L-1} (i >= 1) and y2..y_{L-1} (i < n_res - 2) in [200, 2000] m/z.
        if (i >= 1 && b1 >= 200.0 && b1 <= 2000.0) out_mzs.push_back(b1);
        if (i < n_res - 2 && y1 >= 200.0 && y1 <= 2000.0) out_mzs.push_back(y1);
        if (prec_charge >= 2) {
            if (i >= 1 && b2 >= 200.0 && b2 <= 2000.0) out_mzs.push_back(b2);
            if (i < n_res - 2 && y2 >= 200.0 && y2 <= 2000.0) out_mzs.push_back(y2);
        }
    }
}

template <typename FArea>
inline std::vector<double> compete_dia_fragments_cpp(
    const double* scores,
    const int32_t* prec_idx,
    const int32_t* pair_id,
    const int32_t* decoy_rank,
    const int32_t* run_idx,
    const int32_t* strip_idx,
    const float* rt_apex,
    const FArea* frag_areas,
    int64_t n,
    int n_fa_cols,
    const int64_t* foff_lib,
    const double* fmz_lib,
    const double* run_ms2_tol_ppm,
    const double* run_rt_tol_min,
    int n_runs,
    double sc_cut,
    double floor_sc,
    double max_sc,
    int min_unclaimed,
    int n_threads,
    double null_med = 0.0,
    const double* fint_lib = nullptr,
    const std::vector<std::string>* mod_seqs = nullptr,
    const int32_t* lib_charge = nullptr,
    bool default_carbam_c = false, const float* fint32 = nullptr,
    const float* mobility = nullptr, const double* run_mobility_tol = nullptr   // peptides at another mobility do not share their signal
) {
    std::vector<double> sc_out(scores, scores + n);
    if (n < 2 || n_runs <= 0) return sc_out;
    const double span_sc = std::max(1.0, max_sc - floor_sc);

    // Compute per-run max strip index to form compact flat bucket IDs
    std::vector<int32_t> max_strip(static_cast<size_t>(n_runs), -1);
    std::vector<int64_t> active;
    active.reserve(static_cast<size_t>(n / 8 + 64));
    for (int64_t i = 0; i < n; ++i) {
        if (scores[i] >= sc_cut) {
            int ri = run_idx[i];
            int si = strip_idx[i];
            if (ri >= 0 && ri < n_runs && si >= 0) {
                active.push_back(i);
                if (si > max_strip[static_cast<size_t>(ri)]) max_strip[static_cast<size_t>(ri)] = si;
            }
        }
    }
    if (active.size() < 2) return sc_out;

    std::vector<int32_t> run_off(static_cast<size_t>(n_runs + 1), 0);
    for (int r = 0; r < n_runs; ++r) {
        run_off[static_cast<size_t>(r + 1)] = run_off[static_cast<size_t>(r)] + (max_strip[static_cast<size_t>(r)] + 1);
    }
    const int n_buckets = run_off[static_cast<size_t>(n_runs)];
    if (n_buckets <= 0) return sc_out;

    std::vector<int64_t> counts(static_cast<size_t>(n_buckets), 0);
    for (int64_t idx : active) {
        int b = run_off[static_cast<size_t>(run_idx[idx])] + strip_idx[idx];
        counts[static_cast<size_t>(b)]++;
    }
    std::vector<int64_t> b_off(static_cast<size_t>(n_buckets + 1), 0);
    for (int b = 0; b < n_buckets; ++b) {
        b_off[static_cast<size_t>(b + 1)] = b_off[static_cast<size_t>(b)] + counts[static_cast<size_t>(b)];
    }
    std::vector<int64_t> b_items(active.size());
    std::vector<int64_t> cur = b_off;
    for (int64_t idx : active) {
        int b = run_off[static_cast<size_t>(run_idx[idx])] + strip_idx[idx];
        b_items[static_cast<size_t>(cur[static_cast<size_t>(b)]++)] = idx;
    }

    struct Claim { double rt; double mz; int32_t pid; float mobility; };
    const int nt = n_threads > 0 ? n_threads : 1;
    (void)nt;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (int b = 0; b < n_buckets; ++b) {
        const int64_t lo = b_off[static_cast<size_t>(b)];
        const int64_t hi = b_off[static_cast<size_t>(b + 1)];
        if (hi - lo < 2) continue;
        std::sort(b_items.begin() + lo, b_items.begin() + hi, [&](int64_t a, int64_t c) {
            if (scores[a] != scores[c]) return scores[a] > scores[c];
            if (pair_id[a] != pair_id[c]) return pair_id[a] < pair_id[c];
            if (decoy_rank[a] != decoy_rank[c]) return decoy_rank[a] < decoy_rank[c];
            return prec_idx[a] < prec_idx[c];
        });
        const int ri = run_idx[b_items[static_cast<size_t>(lo)]];
        const double tol_ppm = run_ms2_tol_ppm[ri];
        const double rt_tol = run_rt_tol_min[ri];
        const double mob_tol = mobility != nullptr ? run_mobility_tol[ri] : std::numeric_limits<double>::infinity();
        // 0.01 Da buckets; cap scaled m/z at min(2^(digits-1), INT64_MAX/4) so
        // std::llround retains exact integer resolution in double and mb +/- r_b
        // cannot overflow int64_t.
        constexpr double MZ_BUCKET_SCALE = 100.0;
        constexpr double MAX_BUCKET_KEY = std::min(
            static_cast<double>(int64_t{1} << (std::numeric_limits<double>::digits - 1)),
            static_cast<double>(std::numeric_limits<int64_t>::max() / 4));
        std::unordered_map<int64_t, std::vector<Claim>> claimed;
        claimed.reserve(static_cast<size_t>(std::min<int64_t>((hi - lo) * 2, 65536)));
        double obs_mzs[32];
        double un_mzs[32];
        std::vector<double> theo_mzs;
        theo_mzs.reserve(160);
        for (int64_t pos = lo; pos < hi; ++pos) {
            const int64_t idx = b_items[static_cast<size_t>(pos)];
            const int32_t pi = prec_idx[idx];
            const int64_t fo = foff_lib[pi];
            const int nf = static_cast<int>(std::min<int64_t>(std::min(n_fa_cols, 32), foff_lib[pi + 1] - fo));
            if (nf <= 0) continue;
            const double rt_i = static_cast<double>(rt_apex[idx]);
            const int32_t pid_i = pair_id[idx];
            const float mob_i = mobility != nullptr ? mobility[idx] : 0.0f;
            const auto together = [&](const Claim& cl) noexcept { return std::abs(cl.rt - rt_i) <= rt_tol && static_cast<double>(std::abs(cl.mobility - mob_i)) <= mob_tol; };
            const FArea* fa_row = frag_areas + idx * n_fa_cols;
            int n_obs = 0;
            int n_un = 0;
            double tot_amp = 0.0, un_amp = 0.0;
            double tot_cos = 0.0, un_cos = 0.0;
            for (int k = 0; k < nf; ++k) {
                if (fa_row[k] <= static_cast<FArea>(0)) continue;
                const double fm = fmz_lib[fo + k];
                if (fm <= 0.0 || !(fm * MZ_BUCKET_SCALE <= MAX_BUCKET_KEY)) continue;
                const double a_k = static_cast<double>(fa_row[k]);
                const double amp_k = std::sqrt(a_k);
                const double intensity = fint32 ? static_cast<double>(fint32[fo + k]) : (fint_lib ? fint_lib[fo + k] : 0.0);
                const double p_k = (std::isfinite(intensity) && intensity > 0.0) ? intensity : 0.0;
                const double cos_k = amp_k * std::sqrt(p_k);
                tot_amp += amp_k;
                tot_cos += cos_k;
                const double tol = std::max(0.0015, fm * tol_ppm * 1e-6);
                obs_mzs[n_obs++] = fm;
                bool is_cl = false;
                if (!claimed.empty()) {
                    const int64_t mb = static_cast<int64_t>(std::llround(fm * MZ_BUCKET_SCALE));
                    const double span_bins = std::ceil(tol * MZ_BUCKET_SCALE) + 1.0;
                    if (span_bins * 2.0 + 1.0 > static_cast<double>(claimed.size())) {
                        for (const auto& kv : claimed) {
                            for (const Claim& cl : kv.second) {
                                if (cl.pid != pid_i && together(cl) && std::abs(cl.mz - fm) <= tol) {
                                    is_cl = true;
                                    break;
                                }
                            }
                            if (is_cl) break;
                        }
                    } else {
                        const int64_t r_b = static_cast<int64_t>(span_bins);
                        for (int64_t bb = mb - r_b; bb <= mb + r_b && !is_cl; ++bb) {
                            auto it = claimed.find(bb);
                            if (it == claimed.end()) continue;
                            for (const Claim& cl : it->second) {
                                if (cl.pid != pid_i && together(cl) && std::abs(cl.mz - fm) <= tol) {
                                    is_cl = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (!is_cl) {
                    un_mzs[n_un++] = fm;
                    un_amp += amp_k;
                    un_cos += cos_k;
                }
            }
            if (min_unclaimed <= 0) {
                // Continuous parameter-free unclaimed spectral-cosine competition:
                // u = cos_unclaimed / cos_total in [0, 1]; excess above null_med scales by 1 - (1 - u)^2 = u * (2 - u).
                if (n_obs > 0 && n_un == 0) {
                    sc_out[static_cast<size_t>(idx)] = floor_sc - 1.0 + 1e-3 * (scores[idx] - max_sc) / span_sc;
                } else if (n_obs > 0 && tot_amp > 0.0) {
                    const double u = (tot_cos > 0.0) ? (un_cos / tot_cos) : (un_amp / tot_amp);
                    const double w = u * (2.0 - u);
                    const double s_new = (scores[idx] > null_med) ? (null_med + w * (scores[idx] - null_med)) : scores[idx];
                    sc_out[static_cast<size_t>(idx)] = s_new;
                    if (s_new >= sc_cut) {
                        for (int k = 0; k < n_un; ++k) {
                            const double fm = un_mzs[k];
                            const int64_t mb = static_cast<int64_t>(std::llround(fm * MZ_BUCKET_SCALE));
                            claimed[mb].push_back(Claim{rt_i, fm, pid_i, mob_i});
                        }
                        if (mod_seqs != nullptr && pi >= 0 && static_cast<size_t>(pi) < mod_seqs->size()) {
                            const int pc_i = (lib_charge != nullptr) ? static_cast<int>(lib_charge[pi]) : 2;
                            append_theoretical_by_ions((*mod_seqs)[static_cast<size_t>(pi)], pc_i, default_carbam_c, theo_mzs);
                            for (double tm : theo_mzs) {
                                if (!(tm * MZ_BUCKET_SCALE <= MAX_BUCKET_KEY)) continue;
                                const int64_t mb = static_cast<int64_t>(std::llround(tm * MZ_BUCKET_SCALE));
                                claimed[mb].push_back(Claim{rt_i, tm, pid_i, mob_i});
                            }
                        }
                    }
                }
            } else if (n_obs > 0 && n_un < min_unclaimed) {
                sc_out[static_cast<size_t>(idx)] = floor_sc - 1.0 + 1e-3 * (scores[idx] - max_sc) / span_sc;
            } else if (n_obs > 0) {
                for (int k = 0; k < n_obs; ++k) {
                    const double fm = obs_mzs[k];
                    const int64_t mb = static_cast<int64_t>(std::llround(fm * MZ_BUCKET_SCALE));
                    claimed[mb].push_back(Claim{rt_i, fm, pid_i, mob_i});
                }
            }
        }
    }
    return sc_out;
}


// A tree of depth five as a complete binary heap. Unused splits send every row to the left.
struct HeapTree5 {
    uint8_t col[31]{};
    uint8_t cut[31]{};
    uint8_t hi[31]{};
    double leaf[32]{};
};
constexpr int kHeapRows = 64;

// Adds the leaf values of all trees, in their order, to kHeapRows rows. rank[u * kHeapRows + i]: rank of column u in row i.
// Every split is a comparison of whole columns; the five decisions on the way of a row are the number of its leaf.
CUPELLA_HGB_CLONES inline void add_heap_trees(const HeapTree5* __restrict tree, int64_t n_trees, const uint8_t* __restrict rank, double* __restrict sum) noexcept {
    alignas(64) uint8_t own[31][kHeapRows];
    alignas(64) uint8_t leaf[kHeapRows];
    std::memset(own[0], 0xFF, kHeapRows);
    for (int64_t t = 0; t < n_trees; ++t) {
        const HeapTree5& h = tree[t];
        std::memset(leaf, 0, kHeapRows);
        int node = 0;
        for (int level = 0; level < 5; ++level) {
            const uint8_t bit = static_cast<uint8_t>(16 >> level);
            for (const int end = 2 * node + 1; node < end; ++node) {
                const uint8_t* __restrict r = rank + static_cast<size_t>(h.col[node]) * kHeapRows;
                const uint8_t* __restrict o = own[node];
                const uint8_t cut = h.cut[node], highest = h.hi[node];
                if (level < 4) {
                    uint8_t* __restrict left = own[2 * node + 1];
                    uint8_t* __restrict right = own[2 * node + 2];
                    for (int i = 0; i < kHeapRows; ++i) {
                        const uint8_t above = static_cast<uint8_t>(((r[i] > cut) & (r[i] <= highest)) ? 0xFF : 0);
                        right[i] = static_cast<uint8_t>(o[i] & above);
                        left[i] = static_cast<uint8_t>(o[i] & static_cast<uint8_t>(~above));
                        leaf[i] = static_cast<uint8_t>(leaf[i] | (o[i] & above & bit));
                    }
                } else {
                    for (int i = 0; i < kHeapRows; ++i) {
                        const uint8_t above = static_cast<uint8_t>(((r[i] > cut) & (r[i] <= highest)) ? 0xFF : 0);
                        leaf[i] = static_cast<uint8_t>(leaf[i] | (o[i] & above & bit));
                    }
                }
            }
        }
        for (int i = 0; i < kHeapRows; ++i) sum[i] += h.leaf[leaf[i]];
    }
}

// Zero-copy OpenMP evaluator for flattened numerical flat HistGBDT trees (hgb_core.hpp).
// Evaluates static_cast<double>(x) <= thresh (matches hgb_core.hpp routing); 1t == Nt bit-identical.
inline std::vector<double> score_hgb_trees_indexed(
    const float* X_base, int64_t d_b,
    const float* X_dyn, int64_t d_d,
    const int32_t* idx, int64_t n_eval,
    const int32_t* tree_off, int64_t n_trees,
    const int32_t* feat_idx,
    const double* thresh,
    const double* value,
    const int32_t* left,
    const int32_t* right,
    const uint8_t* is_leaf,
    const uint8_t* miss_left,
    double baseline,
    int n_threads = 0
) {
    std::vector<double> out(static_cast<size_t>(std::max<int64_t>(0, n_eval)), baseline);
    if (n_eval <= 0 || n_trees <= 0) return out;

    const int64_t d_tot = d_b + d_d;
    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    (void)n_threads; (void)nt;
#endif

    // Block rank-and-mask forest evaluator (bit-exact to pointer walk; ~2x faster on trained HGB forests).
    // Safe fallback to pointer walk if any synthetic tree violates <=254 thresholds/col, <=256 leaves, or preorder.
    constexpr uint8_t kMissing = 255;
    bool use_block = (d_tot > 0 && d_tot <= 32767 && n_eval >= 64);
    std::vector<std::vector<double>> thresholds;
    if (use_block) {
        thresholds.assign(static_cast<size_t>(d_tot), {});
        for (int64_t t = 0; t < n_trees && use_block; ++t) {
            const int32_t base = tree_off[t], end = tree_off[t + 1];
            const int32_t tlen = end - base;
            int leaves = 0;
            std::vector<uint8_t> reach(static_cast<size_t>(std::max<int32_t>(1, tlen)), 0);
            if (tlen <= 0) { use_block = false; break; }
            reach[0] = 1;
            for (int32_t u = 0; u < tlen; ++u) {
                if (!reach[static_cast<size_t>(u)]) { use_block = false; break; }
                const int32_t gi = base + u;
                if (is_leaf[gi] != 0) {
                    if (++leaves > 256) { use_block = false; break; }
                } else {
                    if (left[gi] <= u || right[gi] <= u || left[gi] >= tlen || right[gi] >= tlen || left[gi] == right[gi] || reach[static_cast<size_t>(left[gi])] || reach[static_cast<size_t>(right[gi])] || !std::isfinite(thresh[gi])) {
                        use_block = false;
                        break;
                    }
                    reach[static_cast<size_t>(left[gi])] = 1;
                    reach[static_cast<size_t>(right[gi])] = 1;
                    const int32_t f = feat_idx[gi];
                    if (f < 0 || static_cast<int64_t>(f) >= d_tot) { use_block = false; break; }
                    thresholds[static_cast<size_t>(f)].push_back(thresh[gi]);
                }
            }
        }
        if (use_block) {
            for (auto& tv : thresholds) {
                std::sort(tv.begin(), tv.end());
                tv.erase(std::unique(tv.begin(), tv.end()), tv.end());
                if (tv.size() > static_cast<size_t>(kMissing - 1)) { use_block = false; break; }
            }
        }
    }

    // Bit-exact packed depth<=5 branchless binary-heap evaluator (zero mask_buf, row-sequential gather, ~8x faster!)
    if (use_block) {
        std::vector<int32_t> used_cols;
        std::vector<int16_t> col_to_u(static_cast<size_t>(d_tot), -1);
        for (int64_t c = 0; c < d_tot; ++c) {
            if (!thresholds[static_cast<size_t>(c)].empty()) {
                col_to_u[static_cast<size_t>(c)] = static_cast<int16_t>(used_cols.size());
                used_cols.push_back(static_cast<int32_t>(c));
            }
        }
        const int n_used = static_cast<int>(used_cols.size());
        // Check if every tree fits in depth <= 5 (all trained CUPELLA HGB trees have max_depth == 5!)
        bool can_heap5 = (n_used > 0 && n_used <= 255);
        std::vector<HeapTree5> htrees;
        if (can_heap5) {
            htrees.resize(static_cast<size_t>(n_trees));
            auto fill_node = [&](auto&& self, int32_t base, int32_t u, int hp_idx, int dp, HeapTree5& ht) -> bool {
                const int32_t gi = base + u;
                if (is_leaf[gi] != 0) {
                    const double lv = value[gi];
                    // Replicate leaf value across its entire depth-5 subtree (dummy splits col=0, cut=255 -> always left/safe)
                    int lo = hp_idx, hi_i = hp_idx;
                    for (int d_i = dp; d_i < 5; ++d_i) {
                        for (int q = lo; q <= hi_i; ++q) { ht.col[q] = 0; ht.cut[q] = 255; ht.hi[q] = 0; }
                        lo = 2 * lo + 1; hi_i = 2 * hi_i + 2;
                    }
                    for (int q = lo; q <= hi_i; ++q) ht.leaf[q - 31] = lv;
                    return true;
                }
                if (dp >= 5) return false;
                const int32_t f = feat_idx[gi];
                const auto& tv = thresholds[static_cast<size_t>(f)];
                ht.col[hp_idx] = static_cast<uint8_t>(col_to_u[static_cast<size_t>(f)]);
                ht.cut[hp_idx] = static_cast<uint8_t>(std::lower_bound(tv.begin(), tv.end(), thresh[gi]) - tv.begin());
                ht.hi[hp_idx] = (miss_left[gi] != 0) ? static_cast<uint8_t>(kMissing - 1) : kMissing;
                return self(self, base, left[gi], 2 * hp_idx + 1, dp + 1, ht)
                    && self(self, base, right[gi], 2 * hp_idx + 2, dp + 1, ht);
            };
            for (int64_t t = 0; t < n_trees; ++t) {
                if (!fill_node(fill_node, tree_off[t], 0, 0, 0, htrees[static_cast<size_t>(t)])) { can_heap5 = false; break; }
            }
        }
        if (can_heap5) {
            // Threshold tables padded with +inf to a power of two, for ranking without branches.
            std::vector<double> th_pad(static_cast<size_t>(n_used) * 256, std::numeric_limits<double>::infinity());
            std::vector<int> first_step(static_cast<size_t>(n_used));
            for (int u = 0; u < n_used; ++u) {
                const auto& tv = thresholds[static_cast<size_t>(used_cols[static_cast<size_t>(u)])];
                std::copy(tv.begin(), tv.end(), th_pad.begin() + static_cast<std::ptrdiff_t>(u) * 256);
                first_step[static_cast<size_t>(u)] = static_cast<int>(std::bit_ceil(tv.size() + 1) / 2);
            }
            constexpr int kTileS = kHeapRows;
            const int64_t n_tiles = (n_eval + kTileS - 1) / kTileS;
#ifdef _OPENMP
            #pragma omp parallel num_threads(nt) if(nt > 1 && n_eval >= 4096)
#endif
            {
                std::vector<float> ftile(static_cast<size_t>(n_used) * kTileS);
                std::vector<uint8_t> rank(static_cast<size_t>(n_used) * kTileS);
                std::array<double, kTileS> sum;
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int64_t ti = 0; ti < n_tiles; ++ti) {
                    const int64_t a = ti * kTileS;
                    const int m = static_cast<int>(std::min<int64_t>(kTileS, n_eval - a));
                    const int32_t* rptr = idx + a;
                    // Gathered row by row from X_base/X_dyn, so that memory is read in order.
                    for (int i = 0; i < m; ++i) {
                        const int64_t r = rptr[i];
                        const float* __restrict__ xb = (d_b > 0) ? (X_base + r * d_b) : nullptr;
                        const float* __restrict__ xd = (d_d > 0) ? (X_dyn + r * d_d) : nullptr;
                        for (int u = 0; u < n_used; ++u) {
                            const int32_t c = used_cols[static_cast<size_t>(u)];
                            ftile[static_cast<size_t>(u) * kTileS + static_cast<size_t>(i)] = (c < d_b) ? xb[c] : xd[c - d_b];
                        }
                    }
                    // Rank of every value: the number of thresholds below it.
                    for (int u = 0; u < n_used; ++u) {
                        const float* fv = ftile.data() + static_cast<size_t>(u) * kTileS;
                        const double* tp = th_pad.data() + static_cast<size_t>(u) * 256;
                        std::array<int, kTileS> lo{};
                        for (int step = first_step[static_cast<size_t>(u)]; step > 0; step /= 2)
                            for (int i = 0; i < m; ++i) lo[static_cast<size_t>(i)] += (static_cast<double>(fv[i]) > tp[lo[static_cast<size_t>(i)] + step - 1]) ? step : 0;
                        uint8_t* rk = rank.data() + static_cast<size_t>(u) * kTileS;
                        for (int i = 0; i < m; ++i) rk[i] = std::isfinite(fv[i]) ? static_cast<uint8_t>(lo[static_cast<size_t>(i)]) : kMissing;
                    }
                    sum.fill(baseline);
                    add_heap_trees(htrees.data(), n_trees, rank.data(), sum.data());
                    std::copy_n(sum.begin(), m, out.begin() + static_cast<std::ptrdiff_t>(a));
                }
            }
            return out;
        }
    }

    // Exact pointer-walk fallback (non-preorder, >254 thresholds/col, >256 leaves, or small n_eval)
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1 && n_eval >= 4096)
#endif
    for (int64_t k = 0; k < n_eval; ++k) {
        const int64_t r = idx[k];
        const float* __restrict__ xb = (d_b > 0) ? (X_base + r * d_b) : nullptr;
        const float* __restrict__ xd = (d_d > 0) ? (X_dyn + r * d_d) : nullptr;
        double acc = baseline;
        for (int64_t t = 0; t < n_trees; ++t) {
            const int32_t base = tree_off[t];
            int32_t node = 0;
            while (!is_leaf[base + node]) {
                const int32_t f = feat_idx[base + node];
                const double xv = static_cast<double>((f < d_b) ? xb[f] : xd[f - d_b]);
                if (!std::isfinite(xv)) node = miss_left[base + node] ? left[base + node] : right[base + node];
                else node = (xv <= thresh[base + node]) ? left[base + node] : right[base + node];
            }
            acc += value[base + node];
        }
        out[static_cast<size_t>(k)] = acc;
    }
    return out;
}

// Zero-allocation parallel RT model predictor: piecewise-linear monotone interp + clamped Ridge residual.
inline std::vector<double> predict_dia_rt_cpp(
    const double* irt, int64_t n,
    const double* xk, const double* yk, int64_t nk,
    const double* feats, int64_t d_f,
    const double* mu, const double* inv_sd, const double* beta, double bias,
    double rt_min, double rt_max,
    int n_threads = 0, const DiaRtRows* rows = nullptr, const int64_t* indices = nullptr
) {
    std::vector<double> out(static_cast<size_t>(n), rt_min);
    if (n <= 0 || nk <= 0) return out;
    const bool use_ridge = ((feats || rows) && d_f > 0 && mu != nullptr && inv_sd != nullptr && beta != nullptr);
    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
    #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1 && n >= 8192)
#else
    (void)n_threads; (void)nt;
#endif
    for (int64_t i = 0; i < n; ++i) {
        double x = irt[i];
        double p;
        if (x <= xk[0]) {
            p = yk[0];
        } else if (x >= xk[nk - 1]) {
            p = yk[nk - 1];
        } else {
            int64_t lo = 0, hi = nk - 1;
            while (hi - lo > 1) {
                int64_t mid = lo + ((hi - lo) >> 1);
                if (xk[mid] <= x) lo = mid; else hi = mid;
            }
            double den = xk[hi] - xk[lo];
            double t = (den > 0.0) ? ((x - xk[lo]) / den) : 0.0;
            p = yk[lo] + t * (yk[hi] - yk[lo]);
        }
        if (use_ridge) {
            double local[kRtColumns];
            const double* fr = local;
            if (rows) rows->row(static_cast<size_t>(indices ? indices[i] : i), local);
            else fr = feats + i * d_f;
            double acc = bias;
            for (int64_t j = 0; j < d_f; ++j) {
                double z = (fr[j] - mu[j]) * inv_sd[j];
                if (z < -8.0) z = -8.0; else if (z > 8.0) z = 8.0;
                acc += z * beta[j];
            }
            p += acc;
        }
        if (p < rt_min) p = rt_min; else if (p > rt_max) p = rt_max;
        out[static_cast<size_t>(i)] = p;
    }
    return out;
}

// Fast O(N) single-best-peak selector for contiguous entity_key[indices] (tie-break: smallest peak_rank).
inline std::vector<int32_t> best_peak_contiguous_cpp(
    const int32_t* indices, int64_t n,
    const double* scores,
    const int32_t* peak_rank,
    const int64_t* entity_key
) {
    std::vector<int32_t> out;
    if (n <= 0) return out;
    out.reserve(static_cast<size_t>(n / 2 + 16));
    int32_t best_i = indices[0];
    int64_t cur_ek = entity_key[best_i];
    double best_sc = scores[best_i];
    int32_t best_pr = peak_rank[best_i];
    for (int64_t k = 1; k < n; ++k) {
        const int32_t ii = indices[k];
        const int64_t ek = entity_key[ii];
        if (ek != cur_ek) {
            out.push_back(best_i);
            cur_ek = ek;
            best_i = ii;
            best_sc = scores[ii];
            best_pr = peak_rank[ii];
        } else {
            const double sc = scores[ii];
            const int32_t pr = peak_rank[ii];
            if (sc > best_sc || (sc == best_sc && pr < best_pr)) {
                best_i = ii;
                best_sc = sc;
                best_pr = pr;
            }
        }
    }
    out.push_back(best_i);
    return out;
}

// Fast O(N + G log G) exact paired Multi-Knockoff+ q-values for dense pair_id in [0, n_pairs_u).
// Exact bit-identical match to fdr.multi_knockoff_qvalues (drops exact T/D ties; decoys before targets on tie).
inline std::pair<std::vector<double>, std::vector<uint8_t>> multi_knockoff_paired_dense_cpp(
    const double* scores,
    const uint8_t* is_target,
    const int64_t* pair_id,
    int64_t n,
    int64_t n_pairs_u,
    int m
) {
    std::vector<double> q_all(static_cast<size_t>(n), 1.0);
    std::vector<uint8_t> win(static_cast<size_t>(n), 0);
    if (n <= 0 || n_pairs_u <= 0 || m <= 0) return {std::move(q_all), std::move(win)};

    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double> bt_sc(static_cast<size_t>(n_pairs_u), neg_inf);
    std::vector<double> bd_sc(static_cast<size_t>(n_pairs_u), neg_inf);
    std::vector<int64_t> bt_ix(static_cast<size_t>(n_pairs_u), -1);
    std::vector<int64_t> bd_ix(static_cast<size_t>(n_pairs_u), -1);

    for (int64_t i = 0; i < n; ++i) {
        const size_t g = static_cast<size_t>(pair_id[i]);
        const double sc = scores[i];
        if (is_target[i]) {
            if (bt_ix[g] < 0 || sc > bt_sc[g]) { bt_sc[g] = sc; bt_ix[g] = i; }
        } else {
            if (bd_ix[g] < 0 || sc > bd_sc[g]) { bd_sc[g] = sc; bd_ix[g] = i; }
        }
    }

    struct WinItem { double sc; int64_t pid; int64_t ix; uint8_t is_t; };
    std::vector<WinItem> items;
    items.reserve(static_cast<size_t>(std::min<int64_t>(n, n_pairs_u)));
    for (int64_t g = 0; g < n_pairs_u; ++g) {
        const size_t gu = static_cast<size_t>(g);
        if (bt_ix[gu] < 0 && bd_ix[gu] < 0) continue;
        if (bt_sc[gu] > bd_sc[gu]) {
            items.push_back(WinItem{bt_sc[gu], g, bt_ix[gu], 1});
        } else if (bd_sc[gu] > bt_sc[gu]) {
            items.push_back(WinItem{bd_sc[gu], g, bd_ix[gu], 0});
        }
    }
    if (items.empty()) return {std::move(q_all), std::move(win)};

    std::sort(items.begin(), items.end(), [](const WinItem& a, const WinItem& b) {
        if (a.sc != b.sc) return a.sc > b.sc;
        if (a.is_t != b.is_t) return a.is_t < b.is_t; // decoys before targets
        return a.pid < b.pid;
    });

    const size_t nw = items.size();
    const double mf = static_cast<double>(m);
    std::vector<double> fdr(nw, 1.0);
    double tc = 0.0, dc = 0.0;
    for (size_t k = 0; k < nw; ++k) {
        if (items[k].is_t) tc += 1.0; else dc += 1.0;
        fdr[k] = (tc >= 1.0) ? ((1.0 + dc) / (mf * tc)) : 1.0;
    }
    double run_min = 1.0;
    for (size_t k = nw; k-- > 0;) {
        if (fdr[k] < run_min) run_min = fdr[k];
        q_all[static_cast<size_t>(items[k].ix)] = run_min;
        win[static_cast<size_t>(items[k].ix)] = 1;
    }
    return {std::move(q_all), std::move(win)};
}

// Fast O(N + E + G log G) collapse-per-dense-entity + Multi-Knockoff+ q-values.
// Exact bit-identical match to fdr.collapse_and_fdr.
inline std::pair<std::vector<double>, std::vector<uint8_t>> collapse_and_mk_q_dense_cpp(
    const double* scores,
    const uint8_t* is_target,
    const int64_t* pair_id,
    const int64_t* entity_key,
    int64_t n,
    int64_t n_entities,
    int64_t n_pairs_u,
    int m
) {
    std::vector<double> q_all(static_cast<size_t>(n), 1.0);
    std::vector<uint8_t> best_m(static_cast<size_t>(n), 0);
    if (n <= 0 || n_entities <= 0) return {std::move(q_all), std::move(best_m)};

    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double> e_sc(static_cast<size_t>(n_entities), neg_inf);
    std::vector<int64_t> e_ix(static_cast<size_t>(n_entities), -1);
    for (int64_t i = 0; i < n; ++i) {
        const size_t e = static_cast<size_t>(entity_key[i]);
        const double sc = scores[i];
        if (e_ix[e] < 0 || sc > e_sc[e]) { e_sc[e] = sc; e_ix[e] = i; }
    }
    std::vector<int64_t> rep_e, rep_ix;
    std::vector<double> rep_sc;
    std::vector<uint8_t> rep_ist;
    std::vector<int64_t> rep_pid;
    rep_e.reserve(static_cast<size_t>(n_entities));
    rep_ix.reserve(static_cast<size_t>(n_entities));
    rep_sc.reserve(static_cast<size_t>(n_entities));
    rep_ist.reserve(static_cast<size_t>(n_entities));
    rep_pid.reserve(static_cast<size_t>(n_entities));
    for (int64_t e = 0; e < n_entities; ++e) {
        int64_t ix = e_ix[static_cast<size_t>(e)];
        if (ix >= 0) {
            best_m[static_cast<size_t>(ix)] = 1;
            rep_e.push_back(e);
            rep_ix.push_back(ix);
            rep_sc.push_back(scores[ix]);
            rep_ist.push_back(is_target[ix]);
            rep_pid.push_back(pair_id[ix]);
        }
    }
    auto [q_rep, _w] = multi_knockoff_paired_dense_cpp(
        rep_sc.data(), rep_ist.data(), rep_pid.data(),
        static_cast<int64_t>(rep_sc.size()), n_pairs_u, m
    );
    (void)_w;
    std::vector<double> e_q(static_cast<size_t>(n_entities), 1.0);
    for (size_t k = 0; k < rep_e.size(); ++k) e_q[static_cast<size_t>(rep_e[k])] = q_rep[k];
    for (int64_t i = 0; i < n; ++i) q_all[static_cast<size_t>(i)] = e_q[static_cast<size_t>(entity_key[i])];
    return {std::move(q_all), std::move(best_m)};
}

// Fast parallel filler for X_dyn[idx, 0..3] and rt_z[idx] (for single-run fast path).
inline void fill_dia_dyn_1run_cpp(
    const int32_t* idx, int64_t n_sel,
    const double* rt_apex,
    const double* fwhm_scans,
    const int64_t* rt_idx_src,
    const double* pred_by_key,
    double sigma_rt,
    bool rt_valid,
    double inv_fwhm_med,
    float* X_dyn,
    int64_t d_dyn,
    double* rt_z_out,
    int n_threads = 0
) {
    if (n_sel <= 0) return;
    const double inv_sig = 1.0 / std::max(1e-6, sigma_rt);
    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
    #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1 && n_sel >= 16384)
#else
    (void)n_threads; (void)nt;
#endif
    for (int64_t k = 0; k < n_sel; ++k) {
        const int64_t r = idx[k];
        double rz = 0.0;
        if (rt_valid) {
            rz = std::abs(rt_apex[r] - pred_by_key[rt_idx_src[r]]) * inv_sig;
        }
        if (rt_z_out != nullptr) rt_z_out[r] = rz;
        double lr = std::log(std::max(0.5, fwhm_scans[r]) * inv_fwhm_med);
        float* row = X_dyn + r * d_dyn;
        row[0] = static_cast<float>(rz / (1.0 + rz));
        row[1] = static_cast<float>(std::log1p(rz));
        row[2] = static_cast<float>(std::abs(lr));
        row[3] = static_cast<float>(lr);
    }
}

struct DiaIlProtCsr {
    std::vector<int32_t> uniq_il_for_pid;
    std::vector<std::string> all_prots;
    std::vector<int64_t> off_p;
    std::vector<int32_t> ids_p;
};

// Build canonical protein-name-sorted I/L-peptide-to-protein CSR for observed pair_ids (exact match to engine.py).
inline DiaIlProtCsr build_dia_il_prot_csr_cpp(
    const int32_t* uniq_pids, int64_t n_up,
    const int32_t* t_lib_idx,
    const std::vector<std::string>& pair_seqs,
    const std::vector<std::string>& prot_lib
) {
    DiaIlProtCsr out;
    out.uniq_il_for_pid.resize(static_cast<size_t>(n_up), 0);
    std::unordered_map<std::string, int32_t> il_to_id;
    il_to_id.reserve(static_cast<size_t>(n_up) * 2 + 16);
    std::unordered_map<std::string, int32_t> pname_to_id;
    pname_to_id.reserve(65536);
    std::vector<std::vector<int32_t>> il_prots;
    il_prots.reserve(static_cast<size_t>(n_up));
    std::string buf, tok;
    for (int64_t ui = 0; ui < n_up; ++ui) {
        int32_t pid_v = uniq_pids[ui];
        int32_t ti = t_lib_idx[pid_v];
        buf = pair_seqs[static_cast<size_t>(pid_v)];
        for (char& c : buf) if (c == 'I') c = 'L';
        auto [it, ins] = il_to_id.emplace(buf, static_cast<int32_t>(il_prots.size()));
        if (ins) il_prots.emplace_back();
        int32_t iid = it->second;
        out.uniq_il_for_pid[static_cast<size_t>(ui)] = iid;
        auto& vec = il_prots[static_cast<size_t>(iid)];
        const std::string& ps = prot_lib[static_cast<size_t>(ti)];
        size_t pos = 0;
        while (pos <= ps.size()) {
            size_t sc = ps.find(';', pos);
            size_t end = (sc == std::string::npos) ? ps.size() : sc;
            if (end > pos) {
                tok.assign(ps.data() + pos, end - pos);
                auto [pit, pins] = pname_to_id.emplace(tok, static_cast<int32_t>(out.all_prots.size()));
                if (pins) out.all_prots.push_back(tok);
                vec.push_back(pit->second);
            }
            if (sc == std::string::npos) break;
            pos = sc + 1;
        }
    }
    const size_t np = out.all_prots.size();
    std::vector<size_t> p_ord(np);
    for (size_t i = 0; i < np; ++i) p_ord[i] = i;
    std::sort(p_ord.begin(), p_ord.end(), [&](size_t a, size_t b) { return out.all_prots[a] < out.all_prots[b]; });
    std::vector<int32_t> old_to_new(np);
    std::vector<std::string> sorted_prots(np);
    for (size_t ni = 0; ni < np; ++ni) {
        old_to_new[p_ord[ni]] = static_cast<int32_t>(ni);
        sorted_prots[ni] = std::move(out.all_prots[p_ord[ni]]);
    }
    out.all_prots = std::move(sorted_prots);

    out.off_p.resize(il_prots.size() + 1, 0);
    out.ids_p.reserve(il_prots.size() * 2 + 16);
    for (size_t i = 0; i < il_prots.size(); ++i) {
        auto& v = il_prots[i];
        for (int32_t& x : v) x = old_to_new[static_cast<size_t>(x)];
        if (v.size() > 1) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
        }
        out.ids_p.insert(out.ids_p.end(), v.begin(), v.end());
        out.off_p[i + 1] = static_cast<int64_t>(out.ids_p.size());
    }
    return out;
}


// Exact vectorized C++20 match to quant.interference_weighted_precursor_quant over a batch of
// (n_prec_q, n_runs, n_frags) fragment-area matrices (0 = missing/absent -> NaN).
inline std::vector<double> interference_weighted_precursor_quant_batch_cpp(
    const double* F_batch,
    int64_t n_prec_q,
    int64_t n_runs,
    int64_t n_frags,
    int n_threads = 0
) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> out(static_cast<size_t>(n_prec_q * n_runs), qnan);
    if (n_prec_q <= 0 || n_runs <= 0 || n_frags <= 0) return out;
    constexpr double kDelta = 0.01;
    constexpr double kDelta2 = kDelta * kDelta;
    constexpr double kGammaMiss = 0.25;
    constexpr double kCNeg = 0.50;
    static constexpr double kCapMult = 4.0;
    static constexpr double kUSatMax = std::numeric_limits<double>::max() / kCapMult;
    static constexpr double kEtaClamp = 500.0;
    // Preserve bit-exact parity with v0.3.0 on normal u and avoid kCapMult / u overflow on subnormals.
    const auto sat_rel = [](double u) noexcept -> double {
        return (u > kUSatMax) ? kCapMult : ((u * kCapMult) / (u + kCapMult));
    };
    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
    #pragma omp parallel num_threads(nt) if(nt > 1 && n_prec_q >= 2048)
#else
    (void)n_threads; (void)nt;
#endif
    {
        const size_t nr = static_cast<size_t>(n_runs);
        const size_t nf_max = static_cast<size_t>(n_frags);
        const size_t nrf = nr * nf_max;
        std::vector<double> L(nrf);
        std::vector<double> w_snr(nrf);
        std::vector<uint8_t> obs(nrf);
        std::vector<double> row_sum(nr);
        std::vector<double> row_med(nr);
        std::vector<double> row_neff(nr);
        std::vector<double> buf;
        buf.reserve(nrf);
        std::vector<double> dv(std::max(nr, nf_max));
        std::vector<double> dw(std::max(nr, nf_max));
        std::vector<size_t> ord_idx(std::max(nr, nf_max));
        std::vector<uint8_t> vis(nr);
        std::vector<size_t> comp;
        comp.reserve(nr);
        std::vector<size_t> q_bfs;
        q_bfs.reserve(nr);
        std::vector<int64_t> deg_f(nf_max);
        std::vector<int64_t> f_to_act(nf_max);
        std::vector<size_t> act_f;
        act_f.reserve(nf_max);
        std::vector<double> log_prior;
        log_prior.reserve(nr);
        std::vector<double> lap;
        lap.reserve(nr * nr);
        std::vector<double> rhs;
        rhs.reserve(nr);
        std::vector<double> mat_a;
        mat_a.reserve(nr * nr);
        std::vector<double> vec_b;
        vec_b.reserve(nr);
        std::vector<double> beta;
        beta.reserve(nr);
        std::vector<double> alpha;
        alpha.reserve(nf_max);
        std::vector<int64_t> deg_r;
        deg_r.reserve(nr);

        auto nanmed = [&](double* data, size_t cnt) noexcept -> double {
            if (cnt == 0) return qnan;
            size_t mid = cnt / 2;
            std::nth_element(data, data + static_cast<std::ptrdiff_t>(mid), data + cnt);
            double hi = data[mid];
            if (cnt % 2 == 1) return hi;
            double lo = *std::max_element(data, data + static_cast<std::ptrdiff_t>(mid));
            return 0.5 * (lo + hi);
        };

        auto wmedian = [&](const double* v, const double* w, size_t cnt) -> double {
            if (cnt == 0) return qnan;
            if (cnt == 1) return v[0];
            for (size_t i = 0; i < cnt; ++i) ord_idx[i] = i;
            std::stable_sort(ord_idx.begin(), ord_idx.begin() + static_cast<std::ptrdiff_t>(cnt),
                             [&](size_t a, size_t b) { return v[a] < v[b]; });
            double tot = 0.0;
            for (size_t i = 0; i < cnt; ++i) tot += w[ord_idx[i]];
            if (!std::isfinite(tot) || tot <= 0.0) {
                buf.resize(cnt);
                for (size_t i = 0; i < cnt; ++i) buf[i] = v[i];
                return nanmed(buf.data(), cnt);
            }
            const double half = 0.5 * tot;
            double cum = 0.0;
            for (size_t i = 0; i < cnt; ++i) {
                cum += w[ord_idx[i]];
                if (cum >= half - 1e-12 * tot) {
                    if (std::abs(cum - half) <= 1e-12 * tot && i + 1 < cnt) {
                        return 0.5 * (v[ord_idx[i]] + v[ord_idx[i + 1]]);
                    }
                    return v[ord_idx[i]];
                }
            }
            return v[ord_idx[cnt - 1]];
        };

        auto solve_laplacian = [&](size_t k) {
            beta.assign(k, 0.0);
            if (k <= 1) return;
            mat_a = lap;
            vec_b = rhs;
            const double pin = 1.0 / static_cast<double>(k);
            for (size_t i = 0; i < k * k; ++i) mat_a[i] += pin;
            for (size_t col = 0; col < k; ++col) {
                size_t piv = col;
                double best = std::abs(mat_a[col * k + col]);
                for (size_t r = col + 1; r < k; ++r) {
                    double v = std::abs(mat_a[r * k + col]);
                    if (v > best) { best = v; piv = r; }
                }
                if (best < 1e-15) continue;
                if (piv != col) {
                    for (size_t j = col; j < k; ++j) std::swap(mat_a[col * k + j], mat_a[piv * k + j]);
                    std::swap(vec_b[col], vec_b[piv]);
                }
                const double inv_d = 1.0 / mat_a[col * k + col];
                for (size_t r = col + 1; r < k; ++r) {
                    const double fac = mat_a[r * k + col] * inv_d;
                    for (size_t j = col + 1; j < k; ++j) mat_a[r * k + j] -= fac * mat_a[col * k + j];
                    vec_b[r] -= fac * vec_b[col];
                }
            }
            for (size_t ii = k; ii > 0; --ii) {
                const size_t i = ii - 1;
                double s = vec_b[i];
                for (size_t j = i + 1; j < k; ++j) s -= mat_a[i * k + j] * beta[j];
                const double d = mat_a[i * k + i];
                beta[i] = (std::abs(d) > 1e-15) ? (s / d) : ((std::isnan(d) || std::isnan(s)) ? qnan : 0.0);
            }
            double mean_b = 0.0;
            for (size_t i = 0; i < k; ++i) mean_b += beta[i];
            mean_b /= static_cast<double>(k);
            for (size_t i = 0; i < k; ++i) beta[i] -= mean_b;
        };

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t pi = 0; pi < n_prec_q; ++pi) {
            const double* F = F_batch + static_cast<size_t>(pi) * nrf;
            double* po = out.data() + static_cast<size_t>(pi) * nr;
            if (n_runs == 1) {
                double s = 0.0;
                for (size_t f = 0; f < nf_max; ++f) {
                    if (std::isfinite(F[f]) && F[f] > 0.0) s += F[f];
                }
                if (s > 0.0) po[0] = s;
                continue;
            }
            for (size_t r = 0; r < nr; ++r) {
                double rs = 0.0;
                buf.clear();
                for (size_t f = 0; f < nf_max; ++f) {
                    const size_t idx = r * nf_max + f;
                    const double v = F[idx];
                    if (std::isfinite(v) && v > 0.0) {
                        obs[idx] = 1;
                        L[idx] = std::log2(v);
                        rs += v;
                        buf.push_back(v);
                    } else {
                        obs[idx] = 0;
                        L[idx] = qnan;
                    }
                }
                row_sum[r] = rs;
                const double rm = buf.empty() ? 0.0 : nanmed(buf.data(), buf.size());
                row_med[r] = rm;
                double neff = 0.0;
                for (size_t f = 0; f < nf_max; ++f) {
                    const size_t idx = r * nf_max + f;
                    if (obs[idx] && rm > 0.0) {
                        const double s = F[idx] / rm;
                        double w = 0.0;
                        if (s > kDelta) {
                            const double r_inv = kDelta / s;
                            w = 1.0 / (1.0 + r_inv * r_inv);
                        } else {
                            w = (s * s) / (s * s + kDelta2);
                        }
                        w_snr[idx] = w;
                        neff += w;
                    } else {
                        w_snr[idx] = 0.0;
                    }
                }
                row_neff[r] = neff;
            }

            std::fill(vis.begin(), vis.end(), static_cast<uint8_t>(0));
            for (size_t start = 0; start < nr; ++start) {
                if (vis[start] || row_sum[start] <= 0.0) continue;
                comp.clear();
                q_bfs.clear();
                q_bfs.push_back(start);
                vis[start] = 1;
                size_t head = 0;
                while (head < q_bfs.size()) {
                    const size_t u = q_bfs[head++];
                    comp.push_back(u);
                    for (size_t v = 0; v < nr; ++v) {
                        if (vis[v] || row_sum[v] <= 0.0) continue;
                        bool shared = false;
                        for (size_t f = 0; f < nf_max; ++f) {
                            if (obs[u * nf_max + f] && obs[v * nf_max + f]) {
                                shared = true;
                                break;
                            }
                        }
                        if (shared) {
                            vis[v] = 1;
                            q_bfs.push_back(v);
                        }
                    }
                }
                std::sort(comp.begin(), comp.end());
                const size_t k = comp.size();
                if (k == 1) {
                    po[comp[0]] = row_sum[comp[0]];
                    continue;
                }

                act_f.clear();
                for (size_t f = 0; f < nf_max; ++f) {
                    int64_t d = 0;
                    for (size_t i = 0; i < k; ++i) d += obs[comp[i] * nf_max + f];
                    deg_f[f] = d;
                    if (d >= 2) {
                        f_to_act[f] = static_cast<int64_t>(act_f.size());
                        act_f.push_back(f);
                    } else {
                        f_to_act[f] = -1;
                    }
                }
                const size_t nf = act_f.size();
                if (nf == 0) {
                    for (size_t i = 0; i < k; ++i) po[comp[i]] = row_sum[comp[i]];
                    continue;
                }

                log_prior.resize(k);
                for (size_t i = 0; i < k; ++i) {
                    const size_t ri = comp[i];
                    const double rm = row_med[ri];
                    double s_sat_rel = 0.0;
                    for (size_t f = 0; f < nf_max; ++f) {
                        const size_t idx = ri * nf_max + f;
                        if (obs[idx]) {
                            s_sat_rel += sat_rel(F[idx] / rm);
                        }
                    }
                    log_prior[i] = std::log2(rm) + std::log2(std::max(s_sat_rel, 1e-300));
                }

                lap.assign(k * k, 0.0);
                rhs.assign(k, 0.0);
                for (size_t i = 0; i < k; ++i) {
                    const size_t ri = comp[i];
                    for (size_t j = i + 1; j < k; ++j) {
                        const size_t rj = comp[j];
                        size_t cnt = 0;
                        double ws_pair = 0.0;
                        for (size_t fi = 0; fi < nf; ++fi) {
                            const size_t f = act_f[fi];
                            const size_t ii = ri * nf_max + f;
                            const size_t jj = rj * nf_max + f;
                            if (obs[ii] && obs[jj]) {
                                dv[cnt] = L[ii] - L[jj];
                                const double wp = w_snr[ii] * w_snr[jj];
                                dw[cnt] = wp;
                                ws_pair += wp;
                                ++cnt;
                            }
                        }
                        if (cnt == 0) continue;
                        const double rij_raw = wmedian(dv.data(), dw.data(), cnt);
                        const double denom = std::max(1.0, std::max(row_neff[ri], row_neff[rj]));
                        const double le = kGammaMiss * std::max(0.0, denom - ws_pair);
                        const double r_pr = log_prior[i] - log_prior[j];
                        const double rij = (le > 0.0) ? ((ws_pair * rij_raw + le * r_pr) / (ws_pair + le)) : rij_raw;
                        const double wij = std::sqrt(ws_pair + le);
                        lap[i * k + i] += wij;
                        lap[j * k + j] += wij;
                        lap[i * k + j] -= wij;
                        lap[j * k + i] -= wij;
                        rhs[i] += wij * rij;
                        rhs[j] -= wij * rij;
                    }
                }
                solve_laplacian(k);

                alpha.resize(nf);
                for (size_t fi = 0; fi < nf; ++fi) {
                    const size_t f = act_f[fi];
                    size_t cnt = 0;
                    for (size_t i = 0; i < k; ++i) {
                        const size_t ii = comp[i] * nf_max + f;
                        if (obs[ii]) {
                            dv[cnt] = L[ii] - beta[i];
                            dw[cnt] = w_snr[ii];
                            ++cnt;
                        }
                    }
                    alpha[fi] = wmedian(dv.data(), dw.data(), cnt);
                }

                deg_r.assign(k, 0);
                for (size_t i = 0; i < k; ++i) {
                    int64_t d = 0;
                    for (size_t fi = 0; fi < nf; ++fi) d += obs[comp[i] * nf_max + act_f[fi]];
                    deg_r[i] = d;
                }
                buf.clear();
                for (size_t i = 0; i < k; ++i) {
                    if (deg_r[i] < 2) continue;
                    for (size_t fi = 0; fi < nf; ++fi) {
                        const size_t ii = comp[i] * nf_max + act_f[fi];
                        if (obs[ii]) buf.push_back(std::abs(L[ii] - beta[i] - alpha[fi]));
                    }
                }
                const double mad = buf.empty() ? qnan : nanmed(buf.data(), buf.size());
                const double scale = std::isfinite(mad) ? std::max(0.25, 1.4826 * mad) : 0.5;
                const double inv_sc = 1.0 / scale;

                for (size_t i = 0; i < k; ++i) {
                    const size_t ri = comp[i];
                    const double rm = row_med[ri];
                    const double log2_rm = std::log2(rm);
                    double s_cln_rel = 0.0;
                    bool needs_log = false;
                    for (size_t f = 0; f < nf_max; ++f) {
                        const size_t idx = ri * nf_max + f;
                        if (!obs[idx]) continue;
                        const double u = F[idx] / rm;
                        const int64_t fi = f_to_act[f];
                        if (fi >= 0) {
                            const double eta = beta[i] + alpha[static_cast<size_t>(fi)];
                            const double d_eta = eta - log2_rm;
                            if (std::abs(d_eta) > kEtaClamp) needs_log = true;
                            const double z = (L[idx] - eta) * inv_sc;
                            const double wr = (z > 0.0) ? (1.0 / (1.0 + z * z)) : 1.0;
                            const double eta_rel = std::exp2(std::clamp(d_eta, -kEtaClamp, kEtaClamp));
                            s_cln_rel += wr * u + (1.0 - wr) * eta_rel;
                        } else {
                            s_cln_rel += sat_rel(u);
                        }
                    }
                    // Route overflow and |eta - log2_rm| > kEtaClamp to unclamped log2sumexp; keep NaN propagating.
                    if (std::isinf(s_cln_rel) || (needs_log && !std::isnan(s_cln_rel))) {
                        // Unclamped log2-space summation avoids overflow and magic clamps across the full double range.
                        buf.clear();
                        for (size_t f = 0; f < nf_max; ++f) {
                            const size_t idx = ri * nf_max + f;
                            if (!obs[idx]) continue;
                            const int64_t fi = f_to_act[f];
                            if (fi >= 0) {
                                const double eta = beta[i] + alpha[static_cast<size_t>(fi)];
                                const double z = (L[idx] - eta) * inv_sc;
                                const double wr = (z > 0.0) ? (1.0 / (1.0 + z * z)) : 1.0;
                                if (wr > 0.0) buf.push_back(std::log2(wr) + (L[idx] - log2_rm));
                                const double omw = 1.0 - wr;
                                if (omw > 0.0) buf.push_back(std::log2(omw) + (eta - log2_rm));
                            } else {
                                const double sr = sat_rel(F[idx] / rm);
                                if (sr > 0.0) buf.push_back(std::log2(sr));
                            }
                        }
                        double log2_s = std::log2(1e-300);
                        if (!buf.empty()) {
                            double m = buf[0];
                            for (size_t t = 1; t < buf.size(); ++t) {
                                if (buf[t] > m) m = buf[t];
                            }
                            double e_sum = 0.0;
                            for (double lt : buf) e_sum += std::exp2(lt - m);
                            log2_s = std::max(m + std::log2(e_sum), log2_s);
                        }
                        log_prior[i] = log2_rm + log2_s;
                    } else {
                        log_prior[i] = log2_rm + std::log2(std::max(s_cln_rel, 1e-300));
                    }
                }

                lap.assign(k * k, 0.0);
                rhs.assign(k, 0.0);
                for (size_t i = 0; i < k; ++i) {
                    const size_t ri = comp[i];
                    for (size_t j = i + 1; j < k; ++j) {
                        const size_t rj = comp[j];
                        double ws = 0.0;
                        double num = 0.0;
                        bool has_shared = false;
                        for (size_t fi = 0; fi < nf; ++fi) {
                            const size_t f = act_f[fi];
                            const size_t ii = ri * nf_max + f;
                            const size_t jj = rj * nf_max + f;
                            if (!obs[ii] || !obs[jj]) continue;
                            has_shared = true;
                            const double zi = (L[ii] - beta[i] - alpha[fi]) * inv_sc;
                            const double zj = (L[jj] - beta[j] - alpha[fi]) * inv_sc;
                            const double wi = ((zi > 0.0) ? (1.0 / (1.0 + zi * zi)) : (1.0 / (1.0 + kCNeg * zi * zi))) * w_snr[ii];
                            const double wj = ((zj > 0.0) ? (1.0 / (1.0 + zj * zj)) : (1.0 / (1.0 + kCNeg * zj * zj))) * w_snr[jj];
                            const double wp = wi * wj;
                            ws += wp;
                            num += wp * (L[ii] - L[jj]);
                        }
                        if (!has_shared) continue;
                        const double denom = std::max(1.0, std::max(row_neff[ri], row_neff[rj]));
                        const double gap = denom - ws;
                        const double le = (gap > 0.0) ? (kGammaMiss * gap) : (std::isnan(gap) ? qnan : 0.0);
                        const double r_pr = log_prior[i] - log_prior[j];
                        const double rij = (ws > 0.0)
                            ? ((le > 0.0) ? ((num + le * r_pr) / (ws + le)) : (num / ws))
                            : ((ws == 0.0 && le > 0.0) ? r_pr : qnan);
                        const double wij = std::sqrt(ws + le);
                        lap[i * k + i] += wij;
                        lap[j * k + j] += wij;
                        lap[i * k + j] -= wij;
                        lap[j * k + i] -= wij;
                        rhs[i] += wij * rij;
                        rhs[j] -= wij * rij;
                    }
                }
                solve_laplacian(k);

                for (size_t fi = 0; fi < nf; ++fi) {
                    const size_t f = act_f[fi];
                    double ws = 0.0;
                    double num = 0.0;
                    for (size_t i = 0; i < k; ++i) {
                        const size_t ii = comp[i] * nf_max + f;
                        if (!obs[ii]) continue;
                        const double zi = (L[ii] - beta[i] - alpha[fi]) * inv_sc;
                        const double wi = ((zi > 0.0) ? (1.0 / (1.0 + zi * zi)) : (1.0 / (1.0 + kCNeg * zi * zi))) * w_snr[ii];
                        ws += wi;
                        num += wi * (L[ii] - beta[i]);
                    }
                    if (ws > 0.0) alpha[fi] = num / ws;
                }

                double am = alpha[0];
                for (size_t fi = 1; fi < nf; ++fi) {
                    if (alpha[fi] > am) am = alpha[fi];
                }
                double c_sum = 0.0;
                for (size_t fi = 0; fi < nf; ++fi) {
                    const double df = static_cast<double>(deg_f[act_f[fi]]);
                    const double uf = ((df - 1.0) / df) * (static_cast<double>(k) / static_cast<double>(k - 1));
                    c_sum += uf * std::exp2(alpha[fi] - am);
                }
                const double log2_c = am + std::log2(std::max(c_sum, 1e-300));
                for (size_t i = 0; i < k; ++i) {
                    po[comp[i]] = std::exp2(log2_c + beta[i]);
                }
            }
        }
    }
    return out;
}


// Amounts of protein groups in every run (log2, NaN without one) from what every precursor shows in every run in which it was called. Row by row: `run`, the
// areas of its fragments and that of its survey peak, which counts where a fragment is seen; what is not finite and above 0 is absent. Rows of one precursor
// follow each other (`first_row`, n_precursors + 1), and so do the precursors of a group (`first_precursor`, n_groups + 1).
inline std::vector<double> transition_maxlfq(
    const int32_t* run, const float* area, const float* survey, const int64_t* first_row, const int64_t* first_precursor,
    int64_t n_pg, int64_t n_runs, int64_t n_frags, int n_threads = 0
) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> out(static_cast<size_t>(std::max<int64_t>(0, n_pg) * std::max<int64_t>(0, n_runs)), qnan);
    if (n_pg <= 0 || n_runs <= 0 || n_frags <= 0) return out;
    constexpr double kDelta = 0.01;
    constexpr double kDelta2 = kDelta * kDelta;
    constexpr double kCNeg = 0.50;

    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
    #pragma omp parallel num_threads(nt) if(nt > 1 && n_pg >= 64)
#else
    (void)n_threads; (void)nt;
#endif
    {
        const size_t nr = static_cast<size_t>(n_runs);
        const size_t nf = static_cast<size_t>(n_frags);
        std::vector<double> F, M1;              // the precursors of one group by runs (and fragments), 0 = absent
        std::vector<double> T;
        std::vector<double> Ws;
        std::vector<uint8_t> obs;
        std::vector<uint8_t> is_ms2;
        std::vector<double> buf;
        std::vector<double> fbuf(nf);
        std::vector<uint8_t> has_any(nr);
        std::vector<uint8_t> vis(nr);
        std::vector<size_t> comp;
        comp.reserve(nr);
        std::vector<size_t> q_bfs;
        q_bfs.reserve(nr);
        std::vector<double> x0(nr);
        std::vector<double> prof(nr);
        std::vector<double> lap(nr * nr);
        std::vector<double> rhs(nr);
        std::vector<double> mat_a(nr * nr);
        std::vector<double> vec_b(nr);
        std::vector<double> sol(nr);
        std::vector<uint8_t> adj_has(nr * nr);
        std::vector<double> adj_r(nr * nr);
        std::vector<double> adj_w(nr * nr);
        std::vector<size_t> act_t;
        std::vector<double> alpha;
        std::vector<double> Wc;
        std::vector<double> e_abs;

        auto nanmed = [](double* data, size_t cnt) noexcept -> double {
            if (cnt == 0) return std::numeric_limits<double>::quiet_NaN();
            size_t mid = cnt / 2;
            std::nth_element(data, data + static_cast<std::ptrdiff_t>(mid), data + cnt);
            double hi = data[mid];
            if (cnt % 2 == 1) return hi;
            double lo = *std::max_element(data, data + static_cast<std::ptrdiff_t>(mid));
            return 0.5 * (lo + hi);
        };

        auto log2sumexp_vec = [](const double* vals, size_t cnt) noexcept -> double {
            if (cnt == 0) return std::numeric_limits<double>::quiet_NaN();
            double mx = vals[0];
            for (size_t i = 1; i < cnt; ++i) {
                if (vals[i] > mx) mx = vals[i];
            }
            double s = 0.0;
            for (size_t i = 0; i < cnt; ++i) {
                s += std::exp2(vals[i] - mx);
            }
            return mx + std::log2(std::max(s, 1e-300));
        };

        auto solve_pinned_lap = [&](size_t k) {
            sol.assign(k, 0.0);
            if (k <= 1) return;
            const double inv_k = 1.0 / static_cast<double>(k);
            mat_a.resize(k * k);
            vec_b.resize(k);
            for (size_t i = 0; i < k; ++i) {
                vec_b[i] = rhs[i];
                for (size_t j = 0; j < k; ++j) {
                    mat_a[i * k + j] = lap[i * k + j] + inv_k;
                }
            }
            for (size_t col = 0; col < k; ++col) {
                size_t piv = col;
                double mx = std::fabs(mat_a[col * k + col]);
                for (size_t r = col + 1; r < k; ++r) {
                    const double v = std::fabs(mat_a[r * k + col]);
                    if (v > mx) { mx = v; piv = r; }
                }
                if (mx <= 1e-18 || !std::isfinite(mx)) continue;
                if (piv != col) {
                    for (size_t j = col; j < k; ++j) std::swap(mat_a[col * k + j], mat_a[piv * k + j]);
                    std::swap(vec_b[col], vec_b[piv]);
                }
                const double inv_p = 1.0 / mat_a[col * k + col];
                for (size_t r = col + 1; r < k; ++r) {
                    const double fac = mat_a[r * k + col] * inv_p;
                    if (fac == 0.0) continue;
                    for (size_t j = col + 1; j < k; ++j) mat_a[r * k + j] -= fac * mat_a[col * k + j];
                    vec_b[r] -= fac * vec_b[col];
                }
            }
            for (size_t ii = k; ii-- > 0;) {
                double s = vec_b[ii];
                for (size_t j = ii + 1; j < k; ++j) s -= mat_a[ii * k + j] * sol[j];
                const double diag = mat_a[ii * k + ii];
                sol[ii] = (std::fabs(diag) > 1e-18) ? (s / diag) : 0.0;
            }
            double mn = 0.0;
            for (size_t i = 0; i < k; ++i) mn += sol[i];
            mn /= static_cast<double>(k);
            for (size_t i = 0; i < k; ++i) sol[i] -= mn;
        };

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 16)
#endif
        for (int64_t g = 0; g < n_pg; ++g) {
            double* po = out.data() + static_cast<size_t>(g) * nr;
            const int64_t s_i = first_precursor[g];
            const int64_t e_i = first_precursor[g + 1];
            if (e_i <= s_i) continue;
            const size_t n_p = static_cast<size_t>(e_i - s_i);
            F.assign(n_p * nr * nf, 0.0);
            M1.assign(n_p * nr, 0.0);
            for (int64_t p = s_i; p < e_i; ++p) {
                for (int64_t q = first_row[p]; q < first_row[p + 1]; ++q) {
                    const size_t at = static_cast<size_t>(p - s_i) * nr + static_cast<size_t>(run[q]);
                    bool seen = false;
                    for (size_t f = 0; f < nf; ++f) {
                        const float v = area[static_cast<size_t>(q) * nf + f];
                        if (!(std::isfinite(v) && v > 0.0f)) continue;
                        F[at * nf + f] = static_cast<double>(v);
                        seen = true;
                    }
                    if (seen && std::isfinite(survey[q]) && survey[q] > 0.0f) M1[at] = static_cast<double>(survey[q]);
                }
            }
            const size_t max_t = n_p * (nf + 1u);
            T.clear(); Ws.clear(); obs.clear(); is_ms2.clear();
            T.reserve(max_t * nr); Ws.reserve(max_t * nr);
            obs.reserve(max_t * nr); is_ms2.reserve(max_t);

            std::fill(has_any.begin(), has_any.end(), uint8_t(0));
            for (int64_t p = s_i; p < e_i; ++p) {
                const double* Fp = F.data() + static_cast<size_t>(p - s_i) * nr * nf;
                // Compute per-(p, r) MS2 median and relative SNR weights
                std::vector<double> rm_r(nr, 0.0);
                for (size_t r = 0; r < nr; ++r) {
                    size_t cnt = 0;
                    const double* Fpr = Fp + r * nf;
                    for (size_t f = 0; f < nf; ++f) {
                        const double v = Fpr[f];
                        if (std::isfinite(v) && v > 0.0) fbuf[cnt++] = v;
                    }
                    if (cnt > 0) rm_r[r] = nanmed(fbuf.data(), cnt);
                }
                for (size_t f = 0; f < nf; ++f) {
                    bool any_f = false;
                    for (size_t r = 0; r < nr; ++r) {
                        const double v = Fp[r * nf + f];
                        if (std::isfinite(v) && v > 0.0) { any_f = true; break; }
                    }
                    if (!any_f) continue;
                    is_ms2.push_back(1);
                    for (size_t r = 0; r < nr; ++r) {
                        const double v = Fp[r * nf + f];
                        if (std::isfinite(v) && v > 0.0) {
                            T.push_back(std::log2(v));
                            double wr = 1.0;
                            if (rm_r[r] > 0.0) {
                                const double s = v / rm_r[r];
                                if (s > kDelta) {
                                    const double d_s = kDelta / s;
                                    wr = 1.0 / (1.0 + d_s * d_s);
                                } else {
                                    const double s2 = s * s;
                                    wr = s2 / (s2 + kDelta2);
                                }
                            }
                            Ws.push_back(wr);
                            obs.push_back(1);
                            has_any[r] = 1;
                        } else {
                            T.push_back(qnan);
                            Ws.push_back(0.0);
                            obs.push_back(0);
                        }
                    }
                }
                {
                    const double* M1p = M1.data() + static_cast<size_t>(p - s_i) * nr;
                    bool any_m1 = false;
                    for (size_t r = 0; r < nr; ++r) {
                        if (std::isfinite(M1p[r]) && M1p[r] > 0.0) { any_m1 = true; break; }
                    }
                    if (any_m1) {
                        is_ms2.push_back(0);
                        for (size_t r = 0; r < nr; ++r) {
                            const double v = M1p[r];
                            if (std::isfinite(v) && v > 0.0) {
                                T.push_back(std::log2(v));
                                Ws.push_back(1.0);
                                obs.push_back(1);
                                has_any[r] = 1;
                            } else {
                                T.push_back(qnan);
                                Ws.push_back(0.0);
                                obs.push_back(0);
                            }
                        }
                    }
                }
            }

            const size_t nt_tot = is_ms2.size();
            if (nt_tot == 0) continue;

            // Stage 1: Exact pairwise median MaxLFQ
            std::fill(adj_has.begin(), adj_has.end(), uint8_t(0));
            buf.reserve(nt_tot);
            for (size_t i = 0; i < nr; ++i) {
                if (!has_any[i]) continue;
                for (size_t j = i + 1; j < nr; ++j) {
                    if (!has_any[j]) continue;
                    buf.clear();
                    for (size_t t = 0; t < nt_tot; ++t) {
                        if (obs[t * nr + i] && obs[t * nr + j]) {
                            buf.push_back(T[t * nr + i] - T[t * nr + j]);
                        }
                    }
                    if (!buf.empty()) {
                        const double r_ij = nanmed(buf.data(), buf.size());
                        const double w_ij = std::sqrt(static_cast<double>(buf.size()));
                        adj_has[i * nr + j] = adj_has[j * nr + i] = 1;
                        adj_r[i * nr + j] = r_ij;  adj_r[j * nr + i] = -r_ij;
                        adj_w[i * nr + j] = w_ij;  adj_w[j * nr + i] = w_ij;
                    }
                }
            }

            std::fill(x0.begin(), x0.end(), qnan);
            std::fill(vis.begin(), vis.end(), uint8_t(0));
            for (size_t st = 0; st < nr; ++st) {
                if (vis[st] || !has_any[st]) continue;
                comp.clear(); q_bfs.clear();
                q_bfs.push_back(st); vis[st] = 1;
                for (size_t head = 0; head < q_bfs.size(); ++head) {
                    const size_t u = q_bfs[head];
                    comp.push_back(u);
                    for (size_t v = 0; v < nr; ++v) {
                        if (!vis[v] && adj_has[u * nr + v]) {
                            vis[v] = 1; q_bfs.push_back(v);
                        }
                    }
                }
                std::sort(comp.begin(), comp.end());
                const size_t k = comp.size();
                if (k == 1) {
                    const size_t u = comp[0];
                    buf.clear();
                    for (size_t t = 0; t < nt_tot; ++t) {
                        if (is_ms2[t] && obs[t * nr + u]) buf.push_back(T[t * nr + u]);
                    }
                    if (buf.empty()) {
                        for (size_t t = 0; t < nt_tot; ++t) {
                            if (obs[t * nr + u]) buf.push_back(T[t * nr + u]);
                        }
                    }
                    x0[u] = log2sumexp_vec(buf.data(), buf.size());
                    continue;
                }
                lap.assign(k * k, 0.0);
                rhs.assign(k, 0.0);
                for (size_t i = 0; i < k; ++i) {
                    const size_t ui = comp[i];
                    for (size_t j = i + 1; j < k; ++j) {
                        const size_t uj = comp[j];
                        if (!adj_has[ui * nr + uj]) continue;
                        const double wij = adj_w[ui * nr + uj];
                        const double rij = adj_r[ui * nr + uj];
                        lap[i * k + i] += wij; lap[j * k + j] += wij;
                        lap[i * k + j] -= wij; lap[j * k + i] -= wij;
                        rhs[i] += wij * rij;   rhs[j] -= wij * rij;
                    }
                }
                solve_pinned_lap(k);
                // Preserve MS2 total raw intensity scale across component
                buf.clear();
                for (size_t i = 0; i < k; ++i) {
                    const size_t ui = comp[i];
                    for (size_t t = 0; t < nt_tot; ++t) {
                        if (is_ms2[t] && obs[t * nr + ui]) buf.push_back(T[t * nr + ui]);
                    }
                }
                if (buf.empty()) {
                    for (size_t i = 0; i < k; ++i) {
                        const size_t ui = comp[i];
                        for (size_t t = 0; t < nt_tot; ++t) {
                            if (obs[t * nr + ui]) buf.push_back(T[t * nr + ui]);
                        }
                    }
                }
                const double sh = log2sumexp_vec(buf.data(), buf.size()) - log2sumexp_vec(sol.data(), k);
                for (size_t i = 0; i < k; ++i) x0[comp[i]] = sol[i] + sh;
            }

            // Stage 2: Smooth 1-step asymmetric Cauchy residual-weighted pairwise Laplacian
            act_t.clear();
            size_t n_fin_x0 = 0;
            for (size_t r = 0; r < nr; ++r) {
                if (std::isfinite(x0[r])) ++n_fin_x0;
            }
            for (size_t t = 0; t < nt_tot; ++t) {
                size_t deg = 0;
                for (size_t r = 0; r < nr; ++r) deg += obs[t * nr + r];
                if (deg >= 2) act_t.push_back(t);
            }
            if (act_t.size() < 2 || n_fin_x0 < 2) {
                for (size_t r = 0; r < nr; ++r) po[r] = x0[r];
                continue;
            }
            const size_t na = act_t.size();
            alpha.resize(na);
            e_abs.clear();
            e_abs.reserve(na * nr);
            for (size_t ai = 0; ai < na; ++ai) {
                const size_t t = act_t[ai];
                buf.clear();
                for (size_t r = 0; r < nr; ++r) {
                    if (obs[t * nr + r] && std::isfinite(x0[r])) buf.push_back(T[t * nr + r] - x0[r]);
                }
                const double al = nanmed(buf.data(), buf.size());
                alpha[ai] = al;
                if (std::isfinite(al)) {
                    for (size_t r = 0; r < nr; ++r) {
                        if (obs[t * nr + r] && std::isfinite(x0[r])) {
                            e_abs.push_back(std::fabs((T[t * nr + r] - x0[r]) - al));
                        }
                    }
                }
            }
            double sc = 0.5;
            if (e_abs.size() >= 4) {
                const double mad = nanmed(e_abs.data(), e_abs.size());
                if (std::isfinite(mad)) sc = std::max(0.25, 1.4826 * mad);
            }
            Wc.assign(na * nr, 0.0);
            for (size_t ai = 0; ai < na; ++ai) {
                const size_t t = act_t[ai];
                const double al = alpha[ai];
                for (size_t r = 0; r < nr; ++r) {
                    if (obs[t * nr + r] && std::isfinite(x0[r]) && std::isfinite(al)) {
                        const double z = ((T[t * nr + r] - x0[r]) - al) / sc;
                        const double c_w = (z > 0.0) ? (1.0 / (1.0 + z * z)) : (1.0 / (1.0 + kCNeg * z * z));
                        Wc[ai * nr + r] = Ws[t * nr + r] * c_w;
                    }
                }
            }

            std::fill(adj_has.begin(), adj_has.end(), uint8_t(0));
            for (size_t i = 0; i < nr; ++i) {
                if (!has_any[i]) continue;
                for (size_t j = i + 1; j < nr; ++j) {
                    if (!has_any[j]) continue;
                    double ws = 0.0, num = 0.0;
                    for (size_t ai = 0; ai < na; ++ai) {
                        const size_t t = act_t[ai];
                        if (obs[t * nr + i] && obs[t * nr + j]) {
                            const double wp = Wc[ai * nr + i] * Wc[ai * nr + j];
                            ws += wp;
                            num += wp * (T[t * nr + i] - T[t * nr + j]);
                        }
                    }
                    if (ws > 0.0 && std::isfinite(ws)) {
                        const double r_ij = num / ws;
                        const double w_ij = std::sqrt(ws);
                        adj_has[i * nr + j] = adj_has[j * nr + i] = 1;
                        adj_r[i * nr + j] = r_ij;  adj_r[j * nr + i] = -r_ij;
                        adj_w[i * nr + j] = w_ij;  adj_w[j * nr + i] = w_ij;
                    }
                }
            }

            std::fill(prof.begin(), prof.end(), qnan);
            std::fill(vis.begin(), vis.end(), uint8_t(0));
            for (size_t st = 0; st < nr; ++st) {
                if (vis[st] || !has_any[st]) continue;
                comp.clear(); q_bfs.clear();
                q_bfs.push_back(st); vis[st] = 1;
                for (size_t head = 0; head < q_bfs.size(); ++head) {
                    const size_t u = q_bfs[head];
                    comp.push_back(u);
                    for (size_t v = 0; v < nr; ++v) {
                        if (!vis[v] && adj_has[u * nr + v]) {
                            vis[v] = 1; q_bfs.push_back(v);
                        }
                    }
                }
                std::sort(comp.begin(), comp.end());
                const size_t k = comp.size();
                if (k == 1) {
                    prof[comp[0]] = x0[comp[0]];
                    continue;
                }
                lap.assign(k * k, 0.0);
                rhs.assign(k, 0.0);
                for (size_t i = 0; i < k; ++i) {
                    const size_t ui = comp[i];
                    for (size_t j = i + 1; j < k; ++j) {
                        const size_t uj = comp[j];
                        if (!adj_has[ui * nr + uj]) continue;
                        const double wij = adj_w[ui * nr + uj];
                        const double rij = adj_r[ui * nr + uj];
                        lap[i * k + i] += wij; lap[j * k + j] += wij;
                        lap[i * k + j] -= wij; lap[j * k + i] -= wij;
                        rhs[i] += wij * rij;   rhs[j] -= wij * rij;
                    }
                }
                solve_pinned_lap(k);
                buf.clear();
                for (size_t i = 0; i < k; ++i) {
                    if (std::isfinite(x0[comp[i]])) buf.push_back(x0[comp[i]] - sol[i]);
                }
                const double sh = buf.empty() ? 0.0 : nanmed(buf.data(), buf.size());
                for (size_t i = 0; i < k; ++i) prof[comp[i]] = sol[i] + sh;
            }
            for (size_t r = 0; r < nr; ++r) po[r] = prof[r];
        }
    }
    return out;
}

} // namespace cupella

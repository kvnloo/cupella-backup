#pragma once
// Search of data-dependent fragment spectra against a peptide database.
#include "candidate_tiles.hpp"
#include "chemistry.hpp"
#include "fragment_peaks.hpp"
#include "mzml_reader.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <tuple>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

// What to search, and which peaks are invisible to it.
struct DdaQueries {
    const DdaQuery* list = nullptr;
    int64_t n = 0;
    const uint8_t* claimed = nullptr;   // per peak of the run: 1 = already explained, invisible to this search
};

struct PsmHit {
    int32_t spec_idx = -1;
    int32_t query_idx = -1;     // position in the query list (one query per spectrum by default)
    int32_t scan_num = 0;
    int32_t pf_idx = -1;
    int32_t pair_id = -1;
    int32_t decoy_rank = 0;
    int32_t orig_pep_id = -1;
    int32_t seq_idx = -1;
    int8_t  mod_pos[2] = {-1, -1};
    uint8_t mod_type[2] = {0, 0};
    uint8_t n_mods = 0;
    uint8_t missed = 0;
    uint8_t semi = 0;
    int8_t  charge = 2;
    int8_t  isotope_err = 0;
    uint8_t rank = 0;           // 0 = best overall, 1.. = runner-ups
    float   rt_min = 0.0f;
    double  exp_mz = 0.0;
    double  calc_mass = 0.0;
    double  pre_ppm = 0.0;
    double  pre_da = 0.0;
    // Physics-grounded dimensionless features
    double  hyperscore = 0.0;
    double  poisson_ll = 0.0;
    double  xcorr = 0.0;
    double  xcorr_z = 0.0;
    double  delta_xcorr = 0.0;
    double  nl_xcorr = 0.0;
    double  comb_score = 0.0;
    double  delta_next = 0.0;
    double  delta_poisson = 0.0;
    double  matched_int_frac = 0.0;
    double  sqrt_cosine = 0.0;
    double  series_cont = 0.0;
    double  max_run = 0.0;
    double  n_b = 0.0;
    double  n_y = 0.0;
    double  n_b2 = 0.0;
    double  n_y2 = 0.0;
    double  n_theo = 0.0;
    double  frag_rms_err = 0.0; // normalized by tolerance (dimensionless in [0, 1])
    double  frag_mass_ll = 0.0; // continuous fragment-mass log-Bayes-factor sum
    double  frag_med_ppm = 0.0; // raw signed median residual ppm (for calibration)
    double  frag_med_da = 0.0;  // raw signed median residual Da (for ITMS calibration)
    double  frag_mad_ppm = 0.0; // individual-fragment median |err - med| ppm
    double  frag_mad_da = 0.0;  // individual-fragment median |err - med| Da
    double  ms1_iso_cos = 0.0;
    double  ms1_ppm = 0.0;
    double  ms1_log_int = 0.0;  // log1p(MS1 XIC integrated area in intensity*seconds)
    double  ms1_apex_dt = 0.0;  // |rt_apex - rt_ms2| in minutes
    // Per-spectrum null distribution moments (all candidates scored on this spectrum)
    double  spec_cand_count = 0.0;
    double  spec_score_mean = 0.0;
    double  spec_score_std = 0.0;
    double  spec_score_max2 = 0.0;
};

namespace detail {

// Binary search for highest-intensity peak within [target_mz - tol_da, target_mz + tol_da]
inline int64_t find_best_peak(
    const double* mz,
    const float* inten,
    int64_t lo,
    int64_t hi,
    double target_mz,
    double tol_da
) {
    if (lo >= hi) return -1;
    double left_mz = target_mz - tol_da;
    double right_mz = target_mz + tol_da;
    const double* it = std::lower_bound(mz + lo, mz + hi, left_mz);
    int64_t idx = it - mz;
    int64_t best = -1;
    float best_i = -1.0f;
    while (idx < hi && mz[idx] <= right_mz) {
        if (inten[idx] > best_i) {
            best_i = inten[idx];
            best = idx;
        }
        ++idx;
    }
    return best;
}

// O(1) cell-indexed peak lookup (1.0 Da cells over [0, IDX_SZ))
constexpr int DDA_IDX_SZ = 4096;

inline int clamp_bin(double val, int n_bins) noexcept {
    const double hi = static_cast<double>(n_bins - 1);
    const double clamped = (val > 0.0) ? ((val < hi) ? val : hi) : 0.0;
    return static_cast<int>(clamped);
}

inline int in_range_bin(double val, int n_bins) noexcept {
    if (!(val >= 0.0) || val >= static_cast<double>(n_bins)) return -1;
    return static_cast<int>(val);
}

inline int find_best_indexed(
    const double* mz,
    const float* val,
    const int32_t* cell_off,
    double target_mz,
    double tol_da
) {
    const double left_mz = target_mz - tol_da;
    const double right_mz = target_mz + tol_da;
    if (!(right_mz >= 0.0 && left_mz < static_cast<double>(DDA_IDX_SZ))) [[unlikely]] return -1;
    const int c_lo = (left_mz > 0.0) ? static_cast<int>(left_mz) : 0;
    const int c_hi = (right_mz < static_cast<double>(DDA_IDX_SZ)) ? static_cast<int>(right_mz) : (DDA_IDX_SZ - 1);
    int i_lo = cell_off[c_lo];
    int i_hi = cell_off[c_hi + 1];
    int best = -1;
    float best_v = -1.0f;
    for (int i = i_lo; i < i_hi; ++i) {
        double m = mz[i];
        if (m < left_mz) continue;
        if (m > right_mz) break;
        if (val[i] > best_v) {
            best_v = val[i];
            best = i;
        }
    }
    return best;
}

// cell_off[c] = first peak at or above c Da. Peaks beyond the last cell belong to it.
inline void build_cell_index(const double* mz, int n, int32_t* cell_off) {
    int next = 0;
    for (int i = 0; i < n; ++i) {
        const int c = std::min(static_cast<int>(std::min(std::max(mz[i], 0.0), 1e6)), DDA_IDX_SZ - 1);
        if (c < next) continue;
        std::fill(cell_off + next, cell_off + c + 1, i);
        next = c + 1;
    }
    std::fill(cell_off + next, cell_off + DDA_IDX_SZ + 1, n);
}

// Integrate MS1 XIC peak area around MS2 retention time via local hill-climb + valley peak-following.
// Eliminates DDA trigger-shoulder intensity compression while avoiding jumping across valleys onto
// co-eluting isobaric interferences.
inline void integrate_ms1_xic(
    const SpectraRun& run,
    const std::vector<int32_t>& ms1_indices,
    const std::vector<float>& ms1_rts,
    int32_t nearest_pos,
    float rt_ms2,
    double mono_mz,
    int32_t charge,
    double neutral_mass,
    double pre_tol_ppm,
    double& out_cos,
    double& out_ppm,
    double& out_log_area,
    double& out_apex_dt
) {
    out_cos = 0.0;
    out_ppm = 0.0;
    out_log_area = 0.0;
    out_apex_dt = 0.0;
    const int n_ms1 = static_cast<int>(ms1_indices.size());
    if (n_ms1 == 0 || nearest_pos < 0 || nearest_pos >= n_ms1 || charge <= 0 || mono_mz <= 0.0) return;

    constexpr float WIN_HALF_MIN = 0.75f;
    constexpr int MAX_HALF_SCANS = 80;
    int j_lo = std::max(0, nearest_pos - MAX_HALF_SCANS);
    int j_hi = std::min(n_ms1 - 1, nearest_pos + MAX_HALF_SCANS);
    while (j_lo < nearest_pos && (rt_ms2 - ms1_rts[static_cast<size_t>(j_lo)]) > WIN_HALF_MIN) ++j_lo;
    while (j_hi > nearest_pos && (ms1_rts[static_cast<size_t>(j_hi)] - rt_ms2) > WIN_HALF_MIN) --j_hi;
    const int W = j_hi - j_lo + 1;
    if (W <= 0) return;
    const int c0 = nearest_pos - j_lo;

    constexpr int MAX_W = 2 * MAX_HALF_SCANS + 1;
    double m0[MAX_W], m1[MAX_W], m2[MAX_W], ppm0[MAX_W], sig[MAX_W], sm[MAX_W];
    float rts[MAX_W];

    auto theo = averagine_envelope3(neutral_mass);
    double theo1_ratio = theo[1] / std::max(1e-6, theo[0]);
    double step = MASS_C13_DIFF / static_cast<double>(charge);

    for (int i = 0; i < W; ++i) {
        int pos = j_lo + i;
        rts[i] = ms1_rts[static_cast<size_t>(pos)];
        int32_t sidx = ms1_indices[static_cast<size_t>(pos)];
        int64_t lo = run.offsets[static_cast<size_t>(sidx)];
        int64_t hi = run.offsets[static_cast<size_t>(sidx + 1)];
        double v0 = 0.0, v1 = 0.0, v2 = 0.0, ep = 0.0;
        if (lo < hi) {
            double tmz0 = mono_mz;
            double tol0 = std::max(0.002, tmz0 * pre_tol_ppm * 1e-6);
            int64_t p0 = find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, tmz0, tol0);
            if (p0 >= 0) {
                v0 = static_cast<double>(run.intensity[static_cast<size_t>(p0)]);
                ep = 1e6 * (run.mz[static_cast<size_t>(p0)] - tmz0) / tmz0;
            }
            double tmz1 = mono_mz + step;
            double tol1 = std::max(0.002, tmz1 * pre_tol_ppm * 1e-6);
            int64_t p1 = find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, tmz1, tol1);
            if (p1 >= 0) v1 = static_cast<double>(run.intensity[static_cast<size_t>(p1)]);
            double tmz2 = mono_mz + 2.0 * step;
            double tol2 = std::max(0.002, tmz2 * pre_tol_ppm * 1e-6);
            int64_t p2 = find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, tmz2, tol2);
            if (p2 >= 0) v2 = static_cast<double>(run.intensity[static_cast<size_t>(p2)]);
        }
        m0[i] = v0; m1[i] = v1; m2[i] = v2; ppm0[i] = ep;
        // Averagine-bounded M0 + M1 suppresses co-eluting M+1 interference at low abundance
        double v1_eff = (v0 > 0.0) ? std::min(v1, v0 * theo1_ratio * 2.0) : 0.0;
        sig[i] = v0 + v1_eff;
    }

    // 3-point triangular smoothing [0.25, 0.5, 0.25] for stable apex/valley detection
    for (int i = 0; i < W; ++i) {
        double l = (i > 0) ? sig[i - 1] : sig[i];
        double r = (i + 1 < W) ? sig[i + 1] : sig[i];
        sm[i] = 0.25 * l + 0.5 * sig[i] + 0.25 * r;
    }

    // Seed apex search at c0 (or nearest nonzero scan within +-0.12 min if trigger fell in a 1-scan dropout)
    int seed = c0;
    if (sm[seed] <= 0.0) {
        double best_d = 1e9;
        for (int i = 0; i < W; ++i) {
            if (sm[i] > 0.0) {
                double d = std::abs(static_cast<double>(rts[i] - rt_ms2));
                if (d <= 0.12 && d < best_d) {
                    best_d = d;
                    seed = i;
                }
            }
        }
    }
    if (sm[seed] <= 0.0) {
        // Fallback: check if M+1 alone exists at nearest scan (for isotope cosine feature only)
        double sum_raw = m0[c0] + m1[c0] + m2[c0];
        if (sum_raw > 0.0) {
            double nobs = std::sqrt(m0[c0]*m0[c0] + m1[c0]*m1[c0] + m2[c0]*m2[c0]);
            if (nobs > 0.0) out_cos = (m0[c0]*theo[0] + m1[c0]*theo[1] + m2[c0]*theo[2]) / nobs;
        }
        return;
    }

    // Climb uphill both left and right from seed (up to +-0.30 min), allowing tiny <=10% jitter
    auto climb = [&](int dir) -> int {
        int cur = seed;
        int best = seed;
        double best_v = sm[seed];
        while (true) {
            int nxt = cur + dir;
            if (nxt < 0 || nxt >= W) break;
            if (std::abs(rts[nxt] - rt_ms2) > 0.30f) break;
            if (sm[nxt] <= 0.0) break;
            if (sm[nxt] >= best_v) {
                best_v = sm[nxt];
                best = nxt;
                cur = nxt;
            } else if (sm[nxt] >= 0.88 * best_v) {
                cur = nxt;
            } else {
                break;
            }
        }
        return best;
    };
    int a_l = climb(-1);
    int a_r = climb(+1);
    int apex = (sm[a_r] >= sm[a_l]) ? a_r : a_l;
    double apex_v = sm[apex];

    // Walk downhill left and right to chromatographic peak boundaries (valley or baseline)
    int pk_l = apex;
    double min_l = apex_v;
    int zeros_l = 0;
    for (int i = apex - 1; i >= 0; --i) {
        if (sig[i] <= 0.0) ++zeros_l; else zeros_l = 0;
        if (zeros_l >= 2) break;
        if (sm[i] < min_l) min_l = sm[i];
        if (sm[i] > 1.25 * min_l && min_l < 0.75 * apex_v) break;
        pk_l = i;
        if (sm[i] < 0.015 * apex_v) break;
    }
    int pk_r = apex;
    double min_r = apex_v;
    int zeros_r = 0;
    for (int i = apex + 1; i < W; ++i) {
        if (sig[i] <= 0.0) ++zeros_r; else zeros_r = 0;
        if (zeros_r >= 2) break;
        if (sm[i] < min_r) min_r = sm[i];
        if (sm[i] > 1.25 * min_r && min_r < 0.75 * apex_v) break;
        pk_r = i;
        if (sm[i] < 0.015 * apex_v) break;
    }

    // Trapezoidal area in intensity * seconds over [pk_l, pk_r]
    double area = 0.0;
    if (pk_l < pk_r) {
        for (int i = pk_l; i < pk_r; ++i) {
            double dt_s = std::max(0.0, static_cast<double>(rts[i + 1] - rts[i]) * 60.0);
            area += 0.5 * (sig[i] + sig[i + 1]) * dt_s;
        }
    }
    if (area <= 0.0) {
        double dt_s = 1.0;
        if (apex > 0 && apex + 1 < W) dt_s = 0.5 * static_cast<double>(rts[apex + 1] - rts[apex - 1]) * 60.0;
        else if (apex > 0) dt_s = static_cast<double>(rts[apex] - rts[apex - 1]) * 60.0;
        else if (apex + 1 < W) dt_s = static_cast<double>(rts[apex + 1] - rts[apex]) * 60.0;
        area = sig[apex] * std::max(0.05, dt_s);
    }
    out_log_area = std::log1p(std::max(0.0, area));
    out_apex_dt = std::abs(static_cast<double>(rts[apex] - rt_ms2));

    // Apex isotope cosine & M0 ppm averaged over [apex-1, apex+1] (restricted to [pk_l, pk_r])
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, wp = 0.0, sp = 0.0;
    int e_lo = std::max(pk_l, apex - 1);
    int e_hi = std::min(pk_r, apex + 1);
    for (int i = e_lo; i <= e_hi; ++i) {
        s0 += m0[i]; s1 += m1[i]; s2 += m2[i];
        if (m0[i] > 0.0) { sp += m0[i] * ppm0[i]; wp += m0[i]; }
    }
    if (wp > 0.0) out_ppm = sp / wp;
    double nobs = std::sqrt(s0*s0 + s1*s1 + s2*s2);
    if (nobs > 0.0) {
        out_cos = (s0*theo[0] + s1*theo[1] + s2*theo[2]) / nobs;
    }
}

// Strictly label-free deterministic tie-break hash (never touches decoy_rank, seq_idx, or pf_idx).

inline uint64_t label_free_cand_hash(
    const Peptidoform& pf,
    std::string_view seq,
    int8_t charge,
    int8_t iso_err
) {
    uint64_t h = fnv1a_64(seq);
    uint64_t p = static_cast<uint64_t>(static_cast<uint32_t>(pf.pair_id));
    uint64_t meta = static_cast<uint64_t>(static_cast<uint8_t>(charge))
                  | (static_cast<uint64_t>(static_cast<uint8_t>(iso_err)) << 8)
                  | (static_cast<uint64_t>(pf.n_mods) << 16)
                  | (static_cast<uint64_t>(pf.mod_type[0]) << 24)
                  | (static_cast<uint64_t>(static_cast<uint8_t>(pf.mod_pos[0])) << 32)
                  | (static_cast<uint64_t>(pf.mod_type[1]) << 40)
                  | (static_cast<uint64_t>(static_cast<uint8_t>(pf.mod_pos[1])) << 48);
    h ^= splitmix64(p);
    h ^= splitmix64(meta);
    return splitmix64(h);
}

} // namespace detail

// Full score of one candidate against one fragment spectrum, with the evidence it is made of.
struct ScoredCandidate {
    int32_t pf_idx = -1;
    int8_t charge = 0;
    int8_t iso_err = 0;
    double hyperscore = 0.0, poisson_ll = 0.0, xcorr = 0.0, xcorr_z = 0.0, nl_xcorr = 0.0;
    double matched_int_frac = 0.0, sqrt_cosine = 0.0, series_cont = 0.0, max_run = 0.0;
    double n_b = 0.0, n_y = 0.0, n_b2 = 0.0, n_y2 = 0.0, n_theo = 0.0;
    double frag_rms_err = 0.0, frag_mass_ll = 0.0, pre_ppm = 0.0, pre_da = 0.0;
    double comb = 0.0;
};

// Second stage of the search: one prepared spectrum and the full score of single candidates.
//   xcorr        background-subtracted signal on square-root intensities, scaled within 100 Da; the background is the
//                average within +-75 Da. xcorr_z is its Bennett tail bound.
//   hyperscore   b! y! times the matched intensity, on the peaks that stand out from the noise
//   poisson_ll   evidence of matched and missed ions against chance matches, on the same peaks
//   frag_mass_ll evidence of the fragment mass errors
// The combined score adds the evidence of the precursor mass error and the isotope offset.
class SpectrumScorer {
public:
    static constexpr int kCells = detail::DDA_IDX_SZ;       // 1 Da each
    static constexpr int kMostResidues = 128;
    static constexpr int kReach = 75;                       // cells on either side that make up the background

    SpectrumScorer(const DigestDB& db, const SearchSettings& set)
        : db_(db), set_(set), ppm_(set.fragment.ppm * 1e-6), scale_(1.0 + set.fragment.shift_ppm * 1e-6), constant_(set.fragment.ppm <= 0.0),
          inverse_sigma_(1.0 / std::max(0.8, set.precursor_sigma_ppm)), cell_(kCells + 1), kept_cell_(kCells + 1), sum_(kCells + 1), sum_sq_(kCells + 1),
          mean_(kCells), mean_sq_(kCells), near_(kCells * kSlots / 64) {}

    // False if the spectrum has too few peaks to search.
    bool load(const SpectraRun& run, int64_t spectrum, const uint8_t* claimed, const std::vector<Interval>& hidden) {
        if (!peaks_.load(run, spectrum, claimed, hidden, set_.fragment)) return false;
        const CleanPeaks& c = peaks_;
        const size_t n = c.mz.size();
        detail::build_cell_index(c.mz.data(), static_cast<int>(n), cell_.data());
        double y = 0.0, y_sq = 0.0;
        size_t below = 0;
        for (size_t i = 0; i < n; ++i) {        // sums over all peaks below each cell
            const size_t at = static_cast<size_t>(detail::clamp_bin(c.mz[i], kCells)) + 1;
            if (at > below) {
                std::fill(sum_.begin() + static_cast<std::ptrdiff_t>(below), sum_.begin() + static_cast<std::ptrdiff_t>(at), y);
                std::fill(sum_sq_.begin() + static_cast<std::ptrdiff_t>(below), sum_sq_.begin() + static_cast<std::ptrdiff_t>(at), y_sq);
                below = at;
            }
            const double v = static_cast<double>(c.relative[i]);
            y += v;
            y_sq += v * v;
        }
        std::fill(sum_.begin() + static_cast<std::ptrdiff_t>(below), sum_.end(), y);
        std::fill(sum_sq_.begin() + static_cast<std::ptrdiff_t>(below), sum_sq_.end(), y_sq);
        first_cell_ = detail::clamp_bin(c.mz.front() - 2.0, kCells);
        last_cell_ = detail::clamp_bin(c.mz.back() + 2.0, kCells);
        const auto mean = [&](int k) {
            const size_t lo = static_cast<size_t>(std::max(0, k - kReach)), hi = static_cast<size_t>(std::min(kCells, k + kReach + 1)), u = static_cast<size_t>(k);
            const double inverse = 1.0 / static_cast<double>(hi - lo);
            mean_[u] = (sum_[hi] - sum_[lo]) * inverse;
            mean_sq_[u] = (sum_sq_[hi] - sum_sq_[lo]) * inverse;
        };
        const int inner = std::max(first_cell_, kReach), outer = std::min(last_cell_, kCells - kReach - 1);
        for (int k = first_cell_; k < std::min(inner, last_cell_ + 1); ++k) mean(k);
        for (int k = std::max(inner, outer + 1); k <= last_cell_; ++k) mean(k);
        const double *a = sum_.data(), *b = sum_sq_.data();
        for (int k = inner; k <= outer; ++k) {
            mean_[static_cast<size_t>(k)] = (a[k + kReach + 1] - a[k - kReach]) * (1.0 / (2 * kReach + 1));
            mean_sq_[static_cast<size_t>(k)] = (b[k + kReach + 1] - b[k - kReach]) * (1.0 / (2 * kReach + 1));
        }
        kept_mz_.clear(); kept_intensity_.clear(); kept_root_.clear();
        for (size_t i = 0; i < n; ++i) {
            if (c.kept[i] == 0) continue;
            kept_mz_.push_back(c.mz[i]);
            kept_intensity_.push_back(c.intensity[i]);
            kept_root_.push_back(std::sqrt(c.intensity[i]));
        }
        detail::build_cell_index(kept_mz_.data(), static_cast<int>(kept_mz_.size()), kept_cell_.data());
        for (int bin = 0; bin < CleanPeaks::kBins; ++bin) {
            const size_t u = static_cast<size_t>(bin);
            log_rate_[u] = constant_ ? 0.0 : -std::log(std::max(1e-30, 2.0 * ppm_ * c.density[u]));
            const double chance = c.chance(bin, set_.fragment.da);
            surprise_[u] = -std::log(chance);
            penalty_[u] = surprise_[u] * chance * c.mean_weight[u];
        }
        // Most ions lie near no peak at all; one bit per 1/32 Da tells.
        std::fill(near_.begin(), near_.end(), 0);
        for (double m : c.mz) {
            const double half = std::max(set_.fragment.da, m * ppm_) * 1.002 + 1e-3;
            const int64_t lo = std::clamp<int64_t>(static_cast<int64_t>((m - half) * kSlots), 0, kCells * kSlots - 1), hi = std::clamp<int64_t>(static_cast<int64_t>((m + half) * kSlots), 0, kCells * kSlots - 1);
            for (int64_t k = lo; k <= hi; ++k) near_[static_cast<size_t>(k >> 6)] |= uint64_t{1} << (k & 63);
        }
        inverse_strongest_ = 1.0 / c.strongest;
        inverse_current_ = 1.0 / c.kept_current;
        inverse_root_current_ = 1.0 / std::sqrt(c.kept_current);
        lowest_ = c.mz.front() - 1.0;
        highest_ = c.mz.back() + 1.0;
        return true;
    }

    // False if the candidate explains too little to be reported.
    bool score(const RoughScores::Candidate& candidate, const DdaQuery& query, ScoredCandidate& out) {
        const Peptidoform& pf = db_.peptidoforms[static_cast<size_t>(candidate.peptidoform)];
        const std::string_view seq = db_.seq_view(pf.seq_idx);
        const size_t length = seq.size();
        if (length < 3 || length > static_cast<size_t>(kMostResidues)) return false;
        const double z = static_cast<double>(candidate.charge), true_mz = query.precursor_mz / (1.0 + set_.precursor_shift_ppm * 1e-6);
        const double calc_mz = (pf.neutral_mass + static_cast<double>(candidate.isotope) * MASS_C13_DIFF) / z + MASS_PROTON;
        out = {};
        out.pf_idx = candidate.peptidoform; out.charge = candidate.charge; out.iso_err = candidate.isotope;
        out.pre_da = (true_mz - calc_mz) * z;
        out.pre_ppm = 1e6 * (true_mz - calc_mz) / calc_mz;
        const double z_precursor = out.pre_ppm * inverse_sigma_;
        const double precursor_ll = set_.precursor_sigma_ppm > 0.0 ? -2.5 * std::log1p(0.25 * z_precursor * z_precursor) : 0.0;

        Tally t;
        set_masses(pf, seq);
        visit_ions(seq, candidate.charge, [&](double mz, Ion ion, int charge) { count(mz, ion, charge, t); });

        const int nb = t.n_b + t.n_b2, ny = t.n_y + t.n_y2;
        if (nb + ny > 0) out.hyperscore = log_factorial(nb) + log_factorial(ny) + std::log(std::max(1e-12, (t.matched * inverse_strongest_) * 100.0));
        if (t.signal > 0.0) {
            const double v = std::max(1e-6, t.variance), u = t.signal / v;
            out.xcorr_z = v * (u < 1e-4 ? 0.5 * u * u : (1.0 + u) * std::log1p(u) - u);
        } else if (t.signal < 0.0) {
            out.xcorr_z = t.signal / std::sqrt(std::max(1.0, t.variance));
        }
        out.poisson_ll = t.evidence;
        out.frag_mass_ll = t.mass_evidence;
        out.comb = 0.50 * out.hyperscore + 0.30 * t.evidence + 0.35 * out.xcorr_z + 0.35 * t.mass_evidence + precursor_ll + set_.isotope_prior(candidate.isotope);
        if (nb + ny < 2 && !(t.evidence > 2.0) && !(out.xcorr_z > 4.0)) return false;
        out.xcorr = t.signal;
        out.matched_int_frac = std::min(1.0, t.matched * inverse_current_);
        out.sqrt_cosine = std::min(1.0, t.matched_root * inverse_root_current_ / std::sqrt(static_cast<double>(std::max(1, t.n_theo))));
        out.series_cont = static_cast<double>(t.b_pairs + t.y_pairs) / static_cast<double>(2 * (length - 2));
        out.max_run = static_cast<double>(t.longest);
        out.n_b = t.n_b; out.n_y = t.n_y; out.n_b2 = t.n_b2; out.n_y2 = t.n_y2; out.n_theo = t.n_theo;
        out.frag_rms_err = t.n_errors > 0 ? std::sqrt(t.squared_errors / static_cast<double>(t.n_errors)) : 1.0;
        return true;
    }

    // Background-subtracted signal of the a2 ion and of the losses of water and ammonia from b and y ions.
    double neutral_losses(int32_t pf_idx) {
        const Peptidoform& pf = db_.peptidoforms[static_cast<size_t>(pf_idx)];
        const std::string_view seq = db_.seq_view(pf.seq_idx);
        const size_t length = seq.size();
        set_masses(pf, seq);
        std::array<uint8_t, kMostResidues> water{}, ammonia{};
        uint8_t w = 0, a = 0;
        for (size_t k = 0; k < length; ++k) {
            w = static_cast<uint8_t>(w + (seq[k] == 'S' || seq[k] == 'T' || seq[k] == 'E' || seq[k] == 'D'));
            a = static_cast<uint8_t>(a + (seq[k] == 'R' || seq[k] == 'K' || seq[k] == 'Q' || seq[k] == 'N'));
            water[k] = w; ammonia[k] = a;
        }
        constexpr double kCarbonMonoxide = 27.99491461957;
        double sum = 0.0;
        const auto add = [&](double mz) {
            if (mz < lowest_ || mz > highest_) return;
            const double at = mz * scale_ + set_.fragment.shift_da, half = std::max(set_.fragment.da, at * ppm_);
            const int c = std::clamp(detail::clamp_bin(at, kCells), first_cell_, last_cell_), lo = std::max(0, c - kReach), hi = std::min(kCells, c + kReach + 1);
            const double share = std::min(1.0, 2.0 * half / static_cast<double>(hi - lo));
            const int p = near(at) ? detail::find_best_indexed(peaks_.mz.data(), peaks_.relative.data(), cell_.data(), at, half) : -1;
            sum += (p >= 0 ? static_cast<double>(peaks_.relative[static_cast<size_t>(p)]) : 0.0) - share * (sum_[static_cast<size_t>(hi)] - sum_[static_cast<size_t>(lo)]);
        };
        add(prefix_[1] - kCarbonMonoxide + MASS_PROTON);
        for (size_t k = 1; k + 1 < length; ++k) {
            const double b = prefix_[k] + MASS_PROTON;
            if (water[k] > 0) add(b - MASS_H2O);
            if (ammonia[k] > 0) add(b - MASS_NH3);
            const size_t cut = length - 1 - k;
            const double y = (total_ - prefix_[cut - 1]) + MASS_H2O + MASS_PROTON;
            if (w > water[cut - 1]) add(y - MASS_H2O);
            if (a > ammonia[cut - 1]) add(y - MASS_NH3);
        }
        return sum / std::sqrt(static_cast<double>(length));
    }

    // Median and median absolute deviation of the fragment mass errors, in ppm and Da.
    void mass_errors(PsmHit& h) {
        const Peptidoform& pf = db_.peptidoforms[static_cast<size_t>(h.pf_idx)];
        const std::string_view seq = db_.seq_view(pf.seq_idx);
        set_masses(pf, seq);
        errors_ppm_.clear(); errors_da_.clear();
        visit_ions(seq, h.charge, [&](double mz, Ion, int) {
            if (mz < lowest_ || mz > highest_) return;
            const double at = mz * scale_ + set_.fragment.shift_da;
            const int p = near(at) ? detail::find_best_indexed(kept_mz_.data(), kept_intensity_.data(), kept_cell_.data(), at, std::max(set_.fragment.da, at * ppm_)) : -1;
            if (p < 0) return;
            const double error = kept_mz_[static_cast<size_t>(p)] - at;
            errors_ppm_.push_back(1e6 * error / at);
            errors_da_.push_back(error);
        });
        if (errors_ppm_.empty()) return;
        const auto spread = [](std::vector<double>& v, double& median, double& mad) {
            const auto middle = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
            std::nth_element(v.begin(), middle, v.end());
            median = *middle;
            for (double& x : v) x = std::abs(x - median);
            std::nth_element(v.begin(), middle, v.end());
            mad = 1.4826 * *middle;
        };
        spread(errors_ppm_, h.frag_med_ppm, h.frag_mad_ppm);
        spread(errors_da_, h.frag_med_da, h.frag_mad_da);
    }

private:
    static constexpr int kSlots = 32;       // per Da
    enum class Ion : uint8_t { b, y, other };       // `other` adds signal but does not count as b or y

    struct Tally {
        int n_b = 0, n_y = 0, n_b2 = 0, n_y2 = 0, n_theo = 0;
        int b_run = 0, y_run = 0, b_pairs = 0, y_pairs = 0, longest = 0;
        int n_errors = 0;
        double squared_errors = 0.0;
        double signal = 0.0, variance = 0.0, evidence = 0.0, mass_evidence = 0.0;
        double matched = 0.0, matched_root = 0.0;
    };

    static inline double log_factorial(int n) noexcept {
        static const std::array<double, 256> table = [] { std::array<double, 256> t{}; for (int k = 0; k < 256; ++k) t[static_cast<size_t>(k)] = std::lgamma(k + 1.0); return t; }();
        return table[static_cast<size_t>(std::min(n, 255))];
    }

    inline bool near(double at) const noexcept {
        if (!(at >= 0.0 && at < static_cast<double>(kCells))) return true;
        const uint32_t k = static_cast<uint32_t>(at * kSlots);
        return (near_[k >> 6] >> (k & 63U)) & 1U;
    }

    // Masses of the first k + 1 residues with their modifications, and the number of phosphorylated S and T among them.
    void set_masses(const Peptidoform& pf, std::string_view seq) noexcept {
        double mass = db_.static_nterm_mass;
        uint8_t phospho = 0;
        for (size_t k = 0; k < seq.size(); ++k) {
            mass += db_.aa_table[static_cast<unsigned char>(seq[k])];
            for (uint8_t m = 0; m < pf.n_mods; ++m) {
                if (pf.mod_pos[m] != static_cast<int8_t>(k)) continue;
                mass += db_.var_mod_mass[pf.mod_type[m]];
                phospho = static_cast<uint8_t>(phospho + (pf.mod_type[m] == 2 && (seq[k] == 'S' || seq[k] == 'T')));
            }
            prefix_[k] = mass;
            phospho_[k] = phospho;
        }
        total_ = mass + db_.static_cterm_mass;
    }

    // b2 to b(n-1) and y2 to y(n-1), doubly charged too for precursors of charge 3 and more, then y1. Phosphorylated
    // fragments also lose phosphoric acid.
    template <class Visit>
    inline void visit_ions(std::string_view seq, int charge, const Visit& visit) const {
        const size_t n = seq.size();
        const uint8_t phospho = phospho_[n - 1];
        for (int z = 1; z <= (charge >= 3 ? 2 : 1); ++z) {
            const double inverse = 1.0 / static_cast<double>(z);
            for (size_t k = 1; k + 1 < n; ++k) {
                visit((prefix_[k] + z * MASS_PROTON) * inverse, Ion::b, z);
                if (set_.phospho_losses && z == 1 && phospho_[k] > 0) visit(prefix_[k] - MASS_H3PO4 + MASS_PROTON, Ion::other, 1);
            }
            for (size_t k = 1; k + 1 < n; ++k) {
                const size_t before = n - 2 - k;        // last residue in front of the fragment
                const double y = (total_ - prefix_[before]) + MASS_H2O;
                visit((y + z * MASS_PROTON) * inverse, Ion::y, z);
                if (set_.phospho_losses && z == 1 && phospho > phospho_[before]) visit(y - MASS_H3PO4 + MASS_PROTON, Ion::other, 1);
            }
        }
        visit((total_ - prefix_[n - 2]) + MASS_H2O + MASS_PROTON, Ion::other, 1);
    }

    inline void count(double mz, Ion ion, int charge, Tally& t) const noexcept {
        if (mz < lowest_ || mz > highest_) return;
        const double at = mz * scale_ + set_.fragment.shift_da, half = std::max(set_.fragment.da, at * ppm_), window = 2.0 * half;
        const size_t c = static_cast<size_t>(std::clamp(detail::clamp_bin(at, kCells), first_cell_, last_cell_));
        const double share = std::min(window, 2.0 * kReach + 1.0), background = share * mean_[c], square = share * mean_sq_[c];
        int p = -1, k = -1;
        if (near(at)) {
            p = detail::find_best_indexed(peaks_.mz.data(), peaks_.relative.data(), cell_.data(), at, half);
            if (p >= 0) k = detail::find_best_indexed(kept_mz_.data(), kept_intensity_.data(), kept_cell_.data(), at, half);
        }
        const double y = p >= 0 ? static_cast<double>(peaks_.relative[static_cast<size_t>(p)]) : 0.0, weight = charge == 1 ? 1.0 : 0.75;
        t.signal += weight * (y - background);
        t.variance += weight * weight * std::max(1e-6, square - background * background);

        // Surprise of a chance match, and the expected cost of an ion without peak.
        const size_t b = static_cast<size_t>(CleanPeaks::bin(at));
        double surprise = surprise_[b], penalty = penalty_[b];
        if (!constant_) {
            const double rate = window * peaks_.density[b];
            if (rate > 1e-8 && rate < 0.02 && at * ppm_ >= set_.fragment.da && at >= 10.0 && at < 4096.0) {
                const double chance = rate * (1.0 - rate * (0.5 - rate * 0.16666666666666666));
                surprise = log_rate_[b] - quick_log_mz(at) + rate * (0.5 - rate * 0.041666666666666664);
                penalty = surprise * chance * peaks_.mean_weight[b];
            } else {
                const double chance = peaks_.chance(static_cast<int>(b), half);
                surprise = -std::log(chance);
                penalty = surprise * chance * peaks_.mean_weight[b];
            }
        }
        ++t.n_theo;
        int& run = ion == Ion::b ? t.b_run : t.y_run;
        if (k < 0) {
            t.evidence -= penalty;
            if (ion != Ion::other && charge == 1) run = 0;
            return;
        }
        const double root = static_cast<double>(kept_root_[static_cast<size_t>(k)]);
        t.evidence += surprise * peaks_.weight_of_root(root) - penalty;
        t.matched += static_cast<double>(kept_intensity_[static_cast<size_t>(k)]);
        t.matched_root += root;
        const double error = kept_mz_[static_cast<size_t>(k)] - at, relative = error / half;
        t.squared_errors += relative * relative;
        ++t.n_errors;
        if (set_.fragment_sigma_ppm > 0.0 || set_.fragment_sigma_da > 0.0) {
            const double sigma = std::max({set_.fragment_sigma_da, at * set_.fragment_sigma_ppm * 1e-6, 0.1 * half}), e = error / sigma;
            t.mass_evidence += std::clamp(std::log(0.7978845608028654 * half / sigma) - 2.5 * std::log1p(0.25 * e * e), -2.5, 2.5);
        }
        if (ion == Ion::other) return;
        if (charge == 2) { ++(ion == Ion::b ? t.n_b2 : t.n_y2); return; }
        ++(ion == Ion::b ? t.n_b : t.n_y);
        if (++run >= 2) ++(ion == Ion::b ? t.b_pairs : t.y_pairs);
        t.longest = std::max(t.longest, run);
    }

    // Logarithm of an m/z between 1 and 4096: that of its integer part and two terms of the series for the rest.
    static inline double quick_log_mz(double at) noexcept {
        static const auto table = [] { std::array<std::array<double, 2>, 4097> t{}; for (int k = 1; k <= 4096; ++k) t[static_cast<size_t>(k)] = {std::log(static_cast<double>(k)), 1.0 / k}; return t; }();
        const auto& [whole, inverse] = table[static_cast<size_t>(at)];
        const double d = (at - static_cast<double>(static_cast<int>(at))) * inverse;
        return whole + d * (1.0 - 0.5 * d);
    }

    const DigestDB& db_;
    const SearchSettings& set_;
    const double ppm_, scale_;
    const bool constant_;               // the tolerance does not grow with m/z
    const double inverse_sigma_;
    CleanPeaks peaks_;
    std::vector<double> kept_mz_, errors_ppm_, errors_da_;
    std::vector<float> kept_intensity_, kept_root_;
    std::vector<int32_t> cell_, kept_cell_;
    std::vector<double> sum_, sum_sq_, mean_, mean_sq_;     // relative intensity below each cell; its average per Da around it
    std::vector<uint64_t> near_;
    std::array<double, CleanPeaks::kBins> log_rate_{}, surprise_{}, penalty_{};
    std::array<double, kMostResidues> prefix_{};
    std::array<uint8_t, kMostResidues> phospho_{};
    double total_ = 0.0, lowest_ = 0.0, highest_ = 0.0;
    double inverse_strongest_ = 0.0, inverse_current_ = 0.0, inverse_root_current_ = 0.0;
    int first_cell_ = 0, last_cell_ = 0;
};

namespace detail {

// Sorts the scored candidates of one query and writes the best `top_k` different peptides.
inline void report(const SpectraRun& run, const DigestDB& db, SpectrumScorer& scorer, const DdaQuery& query, const RoughScores::Total& all,
                   std::vector<ScoredCandidate>& scored, int top_k, std::vector<PsmHit>& out) {
    if (scored.empty()) return;
    const auto form = [&](const ScoredCandidate& c) -> const Peptidoform& { return db.peptidoforms[static_cast<size_t>(c.pf_idx)]; };
    // Ties are settled without reference to targets and decoys or to positions in the database.
    const auto better = [&](const ScoredCandidate& a, const ScoredCandidate& b) {
        if (a.comb != b.comb) return a.comb > b.comb;
        if (a.xcorr_z != b.xcorr_z) return a.xcorr_z > b.xcorr_z;
        if (a.hyperscore != b.hyperscore) return a.hyperscore > b.hyperscore;
        if (a.poisson_ll != b.poisson_ll) return a.poisson_ll > b.poisson_ll;
        const Peptidoform &p = form(a), &q = form(b);
        const std::string_view s = db.seq_view(p.seq_idx), t = db.seq_view(q.seq_idx);
        const auto key = [](const ScoredCandidate& c, const Peptidoform& f, std::string_view text) {
            return std::make_tuple(label_free_cand_hash(f, text, c.charge, c.iso_err), text, c.charge, c.iso_err, f.n_mods, f.mod_type[0], f.mod_pos[0], f.mod_type[1], f.mod_pos[1], f.neutral_mass, f.pair_id);
        };
        return key(a, p, s) < key(b, q, t);
    };
    std::sort(scored.begin(), scored.end(), better);
    const size_t refined = std::min<size_t>(16, scored.size());
    for (size_t i = 0; i < refined; ++i) {
        scored[i].nl_xcorr = scorer.neutral_losses(scored[i].pf_idx);
        scored[i].comb += 0.6 * scored[i].nl_xcorr;
    }
    std::sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(refined), better);

    for (size_t i = 0; i < scored.size() && static_cast<int>(out.size()) < top_k; ++i) {
        const ScoredCandidate& c = scored[i];
        const Peptidoform& pf = form(c);
        if (std::any_of(out.begin(), out.end(), [&](const PsmHit& h) { return h.seq_idx == pf.seq_idx; })) continue;
        const auto next = std::find_if(scored.begin(), scored.end(), [&](const ScoredCandidate& o) { return form(o).seq_idx != pf.seq_idx; });
        const ScoredCandidate other = next == scored.end() ? ScoredCandidate{} : *next;
        PsmHit h{};
        h.spec_idx = query.spec_idx;
        h.scan_num = run.scan_num[static_cast<size_t>(query.spec_idx)];
        h.pf_idx = c.pf_idx; h.pair_id = pf.pair_id; h.decoy_rank = pf.decoy_rank; h.orig_pep_id = pf.orig_pep_id; h.seq_idx = pf.seq_idx;
        for (int m = 0; m < 2; ++m) { h.mod_pos[m] = pf.mod_pos[m]; h.mod_type[m] = pf.mod_type[m]; }
        h.n_mods = pf.n_mods; h.missed = pf.missed; h.semi = pf.semi; h.charge = c.charge; h.isotope_err = c.iso_err;
        h.rank = static_cast<uint8_t>(out.size());
        h.exp_mz = query.precursor_mz; h.calc_mass = pf.neutral_mass; h.pre_ppm = c.pre_ppm; h.pre_da = c.pre_da;
        h.hyperscore = c.hyperscore; h.poisson_ll = c.poisson_ll; h.xcorr = c.xcorr; h.xcorr_z = c.xcorr_z; h.nl_xcorr = c.nl_xcorr; h.comb_score = c.comb;
        h.delta_xcorr = (c.xcorr - other.xcorr) / std::max(0.5, std::abs(c.xcorr));
        h.delta_next = c.comb - other.comb;
        h.delta_poisson = c.poisson_ll - other.poisson_ll;
        h.matched_int_frac = c.matched_int_frac; h.sqrt_cosine = c.sqrt_cosine; h.series_cont = c.series_cont; h.max_run = c.max_run;
        h.n_b = c.n_b; h.n_y = c.n_y; h.n_b2 = c.n_b2; h.n_y2 = c.n_y2; h.n_theo = c.n_theo;
        h.frag_rms_err = c.frag_rms_err; h.frag_mass_ll = c.frag_mass_ll;
        scorer.mass_errors(h);
        h.spec_cand_count = static_cast<double>(all.n); h.spec_score_mean = all.mean(); h.spec_score_std = all.sd(); h.spec_score_max2 = other.comb;
        out.push_back(h);
    }
}

} // namespace detail
// Full scores for the best candidates of the queries first <= q < last, and the best `top_k` peptides of each. The result
// does not depend on the number of threads or on how the queries are divided into calls.
inline std::vector<PsmHit> full_search(const SpectraRun& run, const DigestDB& db, const SearchSettings& set, const DdaQueries& queries, const RoughScores& rough,
                                       int64_t first, int64_t last, int top_k, bool compute_ms1, [[maybe_unused]] int n_threads) {
    std::vector<int32_t> ms1_indices;
    std::vector<float> ms1_rts;
    if (compute_ms1) {
        for (int64_t i = 0; i < run.n_spectra; ++i) if (run.ms_level[static_cast<size_t>(i)] == 1) ms1_indices.push_back(static_cast<int32_t>(i));
        std::stable_sort(ms1_indices.begin(), ms1_indices.end(), [&](int32_t a, int32_t b) {
            const float x = run.rt_min[static_cast<size_t>(a)], y = run.rt_min[static_cast<size_t>(b)];
            return std::isnan(x) != std::isnan(y) ? !std::isnan(x) : x < y;
        });
        for (int32_t s : ms1_indices) ms1_rts.push_back(run.rt_min[static_cast<size_t>(s)]);
    }
    const DdaQuery* list = queries.list;
    std::vector<int64_t> spectrum;              // first query of every spectrum in the range
    for (int64_t q = first; q < last; ++q) if (q == first || list[q].spec_idx != list[q - 1].spec_idx) spectrum.push_back(q);
    const int64_t n_spectra = static_cast<int64_t>(spectrum.size());
    spectrum.push_back(last);
    std::vector<std::vector<PsmHit>> found(static_cast<size_t>(std::max<int64_t>(0, last - first)));
#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads > 0 ? n_threads : omp_get_max_threads())
#endif
    {
        SpectrumScorer scorer(db, set);
        std::vector<Interval> traces;
        std::vector<ScoredCandidate> scored;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 32)
#endif
        for (int64_t g = 0; g < n_spectra; ++g) {
            const int64_t a = spectrum[static_cast<size_t>(g)], b = spectrum[static_cast<size_t>(g) + 1];
            bool any = false;
            for (int64_t q = a; q < b; ++q) any = any || !rough.empty(q);
            if (!any) continue;
            const int32_t s = list[a].spec_idx;
            int64_t begin = a, end = b;         // all queries of the spectrum, also those outside the range
            while (begin > 0 && list[begin - 1].spec_idx == s) --begin;
            while (end < queries.n && list[end].spec_idx == s) ++end;
            traces.clear();
            for (int64_t q = begin; q < end; ++q) add_precursor_traces(list[q].precursor_mz, list[q].charge, set.phospho_losses, set.fragment, traces);
            if (!scorer.load(run, s, queries.claimed, traces)) continue;
            const float minute = run.rt_min[static_cast<size_t>(s)];
            int32_t survey = -1;
            if (!ms1_rts.empty()) {
                const auto next = std::lower_bound(ms1_rts.begin(), ms1_rts.end(), minute);
                survey = static_cast<int32_t>(next - ms1_rts.begin());
                if (next == ms1_rts.end() || (next != ms1_rts.begin() && minute - *(next - 1) <= *next - minute)) --survey;
            }
            for (int64_t q = a; q < b; ++q) {
                scored.clear();
                for (const RoughScores::Candidate* c = rough.begin(q); c != rough.end(q); ++c) {
                    ScoredCandidate x;
                    if (scorer.score(*c, list[q], x)) scored.push_back(x);
                }
                auto& out = found[static_cast<size_t>(q - first)];
                detail::report(run, db, scorer, list[q], rough.total(q), scored, top_k, out);
                for (PsmHit& h : out) {
                    h.query_idx = static_cast<int32_t>(q);
                    h.rt_min = minute;
                    if (survey < 0) continue;
                    const double mono = (h.calc_mass / static_cast<double>(h.charge) + MASS_PROTON) * (1.0 + set.precursor_shift_ppm * 1e-6);
                    detail::integrate_ms1_xic(run, ms1_indices, ms1_rts, survey, minute, mono, h.charge, h.calc_mass, std::max(10.0, set.precursor_tol_ppm),
                                              h.ms1_iso_cos, h.ms1_ppm, h.ms1_log_int, h.ms1_apex_dt);
                }
            }
        }
    }
    size_t total = 0;
    for (const auto& f : found) total += f.size();
    std::vector<PsmHit> hits;
    hits.reserve(total);
    for (const auto& f : found) hits.insert(hits.end(), f.begin(), f.end());
    return hits;
}

// Searches the precursor that the instrument selected for each fragment spectrum, or for about `max_spectra` of them.
inline std::vector<PsmHit> search_dda(const SpectraRun& run, const DigestDB& db, const SearchSettings& set, int top_k, int max_spectra, bool compute_ms1, int n_threads) {
    std::vector<DdaQuery> own;
    for (int64_t i = 0; i < run.n_spectra; ++i) {
        const size_t s = static_cast<size_t>(i);
        if (run.ms_level[s] == 2) own.push_back({static_cast<int32_t>(i), run.precursor_charge[s], run.precursor_mz[s]});
    }
    if (max_spectra > 0 && own.size() > static_cast<size_t>(max_spectra)) {
        const size_t step = own.size() / static_cast<size_t>(max_spectra);
        size_t n = 0;
        for (size_t i = 0; i < own.size(); i += step) own[n++] = own[i];
        own.resize(n);
    }
    const DdaQueries queries{own.data(), static_cast<int64_t>(own.size()), nullptr};
    return full_search(run, db, set, queries, rough_search(run, db, queries.list, queries.n, nullptr, set, n_threads), 0, queries.n, top_k, compute_ms1, n_threads);
}

// Compute MS1 XIC isotope cosine, apex ppm, log-area, and |rt_apex - rt_ms2| for selected DDA hits only.
// Disjoint-slice parallel over hits: 1t == Nt byte-identical.
inline void compute_dda_ms1_xic(
    const SpectraRun& run,
    const int32_t* spec_idx,
    const double* neutral_mass,
    const int8_t* charge,
    int64_t n_hits,
    double pre_shift_ppm,
    double pre_tol_ppm,
    double* out_cos,
    double* out_ppm,
    double* out_log_int,
    double* out_apex_dt,
    int n_threads = 0
) {
    for (int64_t i = 0; i < n_hits; ++i) {
        out_cos[i] = 0.0;
        out_ppm[i] = 0.0;
        out_log_int[i] = 0.0;
        out_apex_dt[i] = 0.0;
    }
    if (n_hits <= 0 || run.n_spectra <= 0) return;
    std::vector<int32_t> ms1_indices;
    std::vector<float> ms1_rts;
    for (int64_t i = 0; i < run.n_spectra; ++i) {
        if (run.ms_level[static_cast<size_t>(i)] == 1) {
            ms1_indices.push_back(static_cast<int32_t>(i));
            ms1_rts.push_back(run.rt_min[static_cast<size_t>(i)]);
        }
    }
    if (ms1_indices.empty()) return;
    if (ms1_rts.size() > 1) {
        auto rt_less = [](float a, float b) noexcept {
            const bool na = std::isnan(a), nb = std::isnan(b);
            if (na != nb) return !na;
            return a < b;
        };
        if (!std::is_sorted(ms1_rts.begin(), ms1_rts.end(), rt_less)) {
            std::stable_sort(ms1_indices.begin(), ms1_indices.end(), [&](int32_t a, int32_t b) {
                return rt_less(run.rt_min[static_cast<size_t>(a)], run.rt_min[static_cast<size_t>(b)]);
            });
            for (size_t i = 0; i < ms1_indices.size(); ++i) {
                ms1_rts[i] = run.rt_min[static_cast<size_t>(ms1_indices[i])];
            }
        }
    }
    const double tol_use = std::max(10.0, pre_tol_ppm);
    const double sh = 1.0 + pre_shift_ppm * 1e-6;
#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 128)
#else
    (void)n_threads;
#endif
    for (int64_t i = 0; i < n_hits; ++i) {
        int32_t sidx = spec_idx[i];
        if (sidx < 0 || sidx >= run.n_spectra) continue;
        int32_t z = static_cast<int32_t>(charge[i]);
        if (z <= 0) continue;
        float rt_s = run.rt_min[static_cast<size_t>(sidx)];
        auto it = std::lower_bound(ms1_rts.begin(), ms1_rts.end(), rt_s);
        int32_t npos = 0;
        if (it == ms1_rts.end()) npos = static_cast<int32_t>(ms1_rts.size() - 1);
        else if (it != ms1_rts.begin()) {
            size_t i1 = static_cast<size_t>(it - ms1_rts.begin());
            npos = static_cast<int32_t>((rt_s - ms1_rts[i1 - 1] <= ms1_rts[i1] - rt_s) ? (i1 - 1) : i1);
        }
        double mono_mz = ((neutral_mass[i] / static_cast<double>(z)) + MASS_PROTON) * sh;
        detail::integrate_ms1_xic(
            run, ms1_indices, ms1_rts, npos, rt_s, mono_mz, z, neutral_mass[i], tol_use,
            out_cos[i], out_ppm[i], out_log_int[i], out_apex_dt[i]
        );
    }
}

} // namespace cupella

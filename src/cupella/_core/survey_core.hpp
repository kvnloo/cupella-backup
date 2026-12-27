#pragma once
// Known precursors in the survey scans of a data-dependent run: where their isotopes elute together, and how much of them there is.
//
// The chromatograms of M to M+3 are read near a minute and added up, each weighed as an average peptide of this mass predicts and the
// whole by how well a scan agrees with that pattern. Smoothed with the shape of an elution peak of the run, the sum has a maximum where
// the precursor elutes. Its amount is the mean of the three scans at the top of M + M+1 there. A sum over the whole peak would be less
// exact: a weak ion is recorded near its top only, so that what the flanks add depends on how strong it is.
#include "chemistry.hpp"
#include "mzml_reader.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cupella {

struct SurveyRequest { double mz; int32_t charge; float voltage; double lo, hi; };

struct SurveyPeaks {
    static constexpr std::array<const char*, 24> kNames = {
        "iso_cos_area", "iso_cos_apex", "log_area", "log_apex", "log_over_background", "below_share", "between_share", "corr_01", "corr_02", "corr_12",
        "ppm", "abs_ppm", "abs_ppm_1", "ppm_scatter", "log_width_ratio", "n_scans", "share_of_scans", "asymmetry", "log_gap", "share_of_window",
        "ratio_10_error", "ratio_21_error", "ratio_32_error", "area_agreement"};
    std::vector<int32_t> request, rank;
    std::vector<float> x;                                       // rows x kNames
    std::vector<double> minute, first, last, amount;
};

namespace survey_detail {

inline double correlation(const double* a, const double* b, int n) noexcept {
    double ma = 0.0, mb = 0.0;
    for (int i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double aa = 0.0, bb = 0.0, ab = 0.0;
    for (int i = 0; i < n; ++i) { aa += (a[i] - ma) * (a[i] - ma); bb += (b[i] - mb) * (b[i] - mb); ab += (a[i] - ma) * (b[i] - mb); }
    return aa > 0.0 && bb > 0.0 ? ab / std::sqrt(aa * bb) : 0.0;
}

// The chromatograms of one envelope over the survey scans a <= t < a + T.
struct Traces {
    static constexpr int kIsotopes = 4, kAll = kIsotopes + 2;   // M to M+3; a trace below M and one between M and M+1 witness against it
    std::array<double, kIsotopes> e{};                          // shares of the isotopes, scaled to length one
    std::vector<double> y, ppm, sum, smooth, weight;
    int a = 0, T = 0;

    double at(int k, int t) const noexcept { return y[static_cast<size_t>(k * T + t)]; }

    void read(const SpectraRun& run, const SurveyScans::Lane& lane, const SurveyRequest& q, int from, int to, double tol_ppm, double shift_ppm, const std::vector<double>& shape) {
        a = from; T = to - from;
        const double units = (q.mz - MASS_PROTON) * q.charge / AVERAGINE_MASS, one = units * AVERAGINE_HEAVY, two = units * AVERAGINE_HEAVY_2;     // Poisson numbers of single and double neutrons
        e = {1.0, one, 0.5 * one * one + two, one * one * one / 6.0 + one * two};
        double length = 0.0;
        for (double v : e) length += v * v;
        for (double& v : e) v /= std::sqrt(length);
        for (auto* v : {&sum, &smooth, &weight}) v->assign(static_cast<size_t>(T), 0.0);
        y.assign(static_cast<size_t>(kAll * T), 0.0); ppm.assign(static_cast<size_t>(2 * T), 0.0);
        static constexpr std::array<std::pair<int, double>, kAll> kPlaces = {{{kIsotopes, -1.0}, {0, 0.0}, {kIsotopes + 1, 0.5}, {1, 1.0}, {2, 2.0}, {3, 3.0}}};    // by rising m/z: trace, neutrons
        const double centre = q.mz * (1.0 + 1e-6 * shift_ppm), one_neutron = MASS_C13_DIFF / q.charge, share = 1e-6 * tol_ppm;
        for (int t = 0; t < T; ++t) {
            const size_t s = static_cast<size_t>(lane.index[static_cast<size_t>(from + t)]);
            const auto end = run.mz.begin() + run.offsets[s + 1];
            auto p = std::lower_bound(run.mz.begin() + run.offsets[s], end, (centre - one_neutron) * (1.0 - share));
            for (const auto& [k, neutrons] : kPlaces) {
                const double mz = centre + neutrons * one_neutron;
                double& v = y[static_cast<size_t>(k * T + t)];
                while (p != end && *p < mz * (1.0 - share)) ++p;
                for (auto q_p = p; q_p != end && *q_p <= mz * (1.0 + share); ++q_p) {
                    const double signal = run.intensity[static_cast<size_t>(q_p - run.mz.begin())];
                    if (!(std::isfinite(signal) && signal > v)) continue;
                    v = signal;
                    if (k < 2) ppm[static_cast<size_t>(k * T + t)] = 1e6 * (*q_p - mz) / mz;
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            double dot = 0.0, square = 0.0;
            for (int k = 0; k < kIsotopes; ++k) { dot += e[static_cast<size_t>(k)] * at(k, t); square += at(k, t) * at(k, t); }
            sum[static_cast<size_t>(t)] = dot;
            weight[static_cast<size_t>(t)] = square > 0.0 ? dot * dot * dot / square : 0.0;         // the more a scan looks like the envelope, the more it counts
        }
        const int reach = static_cast<int>(shape.size() / 2);
        for (int t = 0; t < T; ++t) {
            double s = 0.0, w = 0.0;
            for (int d = std::max(-reach, -t); d <= std::min(reach, T - 1 - t); ++d) { const double g = shape[static_cast<size_t>(d + reach)]; s += g * weight[static_cast<size_t>(t + d)]; w += g; }
            smooth[static_cast<size_t>(t)] = s / w;
        }
    }

    // M + M+1 in scan t and its two neighbours, the scan itself counted `middle` times.
    double three(int t, double middle) const noexcept {
        double s = 0.0;
        for (int u : {std::max(0, t - 1), std::min(T - 1, t + 1)}) s += at(0, u) + at(1, u);
        return (s + middle * (at(0, t) + at(1, t))) / (2.0 + middle);
    }
    // The scan at the top of M + M+1, at most `near` scans from t.
    int top(int t, int near) const noexcept {
        int best = t;
        for (int s = std::max(0, t - near); s <= std::min(T - 1, t + near); ++s) if (three(s, 2.0) > three(best, 2.0)) best = s;
        return best;
    }
};

} // namespace survey_detail

namespace survey_detail {

// The survey scans of a run by ion mobility voltage (or slice of mobility), and the usual time between two of them.
struct Lanes {
    SurveyScans scans;
    double cycle = 0.0;

    explicit Lanes(const SpectraRun& run) : scans(run) {
        std::vector<double> step;
        for (const auto& l : scans.lanes)
            for (size_t i = 1; i < l.minute.size(); ++i) step.push_back(static_cast<double>(l.minute[i]) - static_cast<double>(l.minute[i - 1]));
        if (step.empty()) return;
        const auto mid = step.begin() + static_cast<std::ptrdiff_t>(step.size() / 2);
        std::nth_element(step.begin(), mid, step.end());
        cycle = *mid;
    }
    const SurveyScans::Lane* at(float voltage) const noexcept {
        const SurveyScans::Lane* best = nullptr;                // another run may have had other voltages: the nearest one
        for (const auto& l : scans.lanes) {
            if (SurveyScans::same(l.voltage, voltage)) return &l;
            if (std::abs(l.voltage - voltage) < (best ? std::abs(best->voltage - voltage) : std::numeric_limits<float>::infinity())) best = &l;
        }
        return best;
    }
    double in_scans(double sigma) const noexcept { return std::max(0.5, sigma / cycle); }
    int max_scans() const noexcept {
        int m = 1;
        for (const auto& l : scans.lanes) m = std::max(m, static_cast<int>(l.minute.size()));
        return m;
    }
};

inline std::pair<int, int> stretch(const std::vector<float>& minute, double lo, double hi) noexcept {
    return {static_cast<int>(std::lower_bound(minute.begin(), minute.end(), static_cast<float>(lo)) - minute.begin()),
            static_cast<int>(std::upper_bound(minute.begin(), minute.end(), static_cast<float>(hi)) - minute.begin())};
}

inline std::vector<double> peak_shape(double sigma, int max_reach = 0) {
    const double raw = std::isfinite(sigma) ? std::ceil(3.0 * sigma) : 1.0;
    const int cap = max_reach > 0 ? max_reach : 65536;
    const int reach = std::clamp(static_cast<int>(std::min(raw, static_cast<double>(cap))), 1, cap);
    std::vector<double> g(static_cast<size_t>(2 * reach + 1));
    const double s2 = sigma * sigma;
    for (int d = -reach; d <= reach; ++d) g[static_cast<size_t>(d + reach)] = std::exp(-0.5 * d * d / s2);
    return g;
}

} // namespace survey_detail

// The best `most` peaks of every request between its minutes lo and hi. `sigma`: width of the run's elution peaks in minutes; `shift_ppm`: of its survey scans.
inline SurveyPeaks survey_peaks(const SpectraRun& run, const std::vector<SurveyRequest>& ask, double tol_ppm, double shift_ppm, double sigma, int most, [[maybe_unused]] int n_threads) {
    constexpr int K = survey_detail::Traces::kIsotopes;
    struct Row { double score, minute, first, last, amount; std::array<float, 24> x; };
    const int64_t n = static_cast<int64_t>(ask.size());
    std::vector<std::vector<Row>> found(ask.size());
    const survey_detail::Lanes lanes(run);
    if (lanes.cycle <= 0.0) return {};
    const double width = lanes.in_scans(sigma);
    const std::vector<double> shape = survey_detail::peak_shape(width);
    const int max_lane_scans = lanes.max_scans();
    const auto clamp_ceil = [&](double raw) noexcept -> int {
        if (!std::isfinite(raw) || raw >= static_cast<double>(max_lane_scans)) return max_lane_scans;
        if (raw <= 1.0) return 1;
        return static_cast<int>(std::ceil(raw));
    };
    const auto clamp_near = [&](double raw) noexcept -> int {
        if (!std::isfinite(raw) || raw >= static_cast<double>(max_lane_scans)) return max_lane_scans;
        if (raw <= 1.0) return 1;
        return std::max(1, static_cast<int>(std::lround(raw)));
    };
    const int pad = clamp_ceil(5.0 * width), near = clamp_near(width);
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        survey_detail::Traces c;
        std::vector<double> outside;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 64)
#endif
        for (int64_t i = 0; i < n; ++i) {
            const SurveyRequest& q = ask[static_cast<size_t>(i)];
            const SurveyScans::Lane* const lane = lanes.at(q.voltage);
            if (lane == nullptr || !(q.hi >= q.lo)) continue;
            const std::vector<float>& minute = lane->minute;
            const auto [from, to] = survey_detail::stretch(minute, q.lo, q.hi);
            if (to <= from) continue;
            c.read(run, *lane, q, std::max(0, from - pad), static_cast<int>(std::min<int64_t>(static_cast<int64_t>(minute.size()), static_cast<int64_t>(to) + static_cast<int64_t>(pad))), tol_ppm, shift_ppm, shape);
            const int T = c.T;
            const auto& smooth = c.smooth;
            const auto& sum = c.sum;
            double all = 0.0;
            for (double v : sum) all += v;
            auto& rows = found[static_cast<size_t>(i)];
            for (int t = from - c.a; t < to - c.a; ++t) {
                const double top = smooth[static_cast<size_t>(t)];
                if (!(top > 0.0) || (t > 0 && smooth[static_cast<size_t>(t - 1)] >= top) || (t + 1 < T && smooth[static_cast<size_t>(t + 1)] > top)) continue;
                int l = t, r = t;                           // down to a tenth of the top, or to where another peak begins
                while (l > 0 && t - l < pad && smooth[static_cast<size_t>(l - 1)] > 0.1 * top && smooth[static_cast<size_t>(l - 1)] <= smooth[static_cast<size_t>(l)]) --l;
                while (r + 1 < T && r - t < pad && smooth[static_cast<size_t>(r + 1)] > 0.1 * top && smooth[static_cast<size_t>(r + 1)] <= smooth[static_cast<size_t>(r)]) ++r;
                const int m = r - l + 1;
                std::array<double, survey_detail::Traces::kAll> area{};
                double total = 0.0, before = 0.0, height = 0.0, n_both = 0.0, n_first = 0.0, mean = 0.0, mean1 = 0.0, w0 = 0.0, w1 = 0.0;
                int best = t;
                for (int s = l; s <= r; ++s) {
                    const double v = sum[static_cast<size_t>(s)];
                    for (int k = 0; k < survey_detail::Traces::kAll; ++k) area[static_cast<size_t>(k)] += c.at(k, s);
                    total += v;
                    if (s < t) before += v;
                    if (v > height) { height = v; best = s; }
                    n_first += c.at(0, s) > 0.0; n_both += c.at(0, s) > 0.0 && c.at(1, s) > 0.0;
                    mean += c.at(0, s) * c.ppm[static_cast<size_t>(s)]; w0 += c.at(0, s);
                    mean1 += c.at(1, s) * c.ppm[static_cast<size_t>(T + s)]; w1 += c.at(1, s);
                }
                if (n_both < 1.0) continue;
                mean /= w0; mean1 /= w1;
                double scatter = 0.0, dot = 0.0, square = 0.0, dot_top = 0.0, square_top = 0.0, half_width = 0.0;
                for (int s = l; s <= r; ++s) { const double d = c.ppm[static_cast<size_t>(s)] - mean; scatter += c.at(0, s) * d * d; half_width += smooth[static_cast<size_t>(s)] >= 0.5 * top; }
                for (int k = 0; k < K; ++k) {
                    const size_t u = static_cast<size_t>(k);
                    dot += c.e[u] * area[u]; square += area[u] * area[u];
                    double v = 0.0;
                    for (int s = std::max(l, best - 1); s <= std::min(r, best + 1); ++s) v += c.at(k, s);
                    dot_top += c.e[u] * v; square_top += v * v;
                }
                outside.clear();                            // background: the middle of what lies beside the peak in the stretch that was read
                for (int s = 0; s < T; ++s) if (s < l || s > r) outside.push_back(sum[static_cast<size_t>(s)]);
                double background = 0.0;
                if (!outside.empty()) { auto mid = outside.begin() + static_cast<std::ptrdiff_t>(outside.size() / 2); std::nth_element(outside.begin(), mid, outside.end()); background = *mid; }
                const auto ratio_error = [&](size_t u) { return area[u] > 0.0 && area[u - 1] > 0.0 ? std::abs(std::log(area[u] / area[u - 1]) - std::log(c.e[u] / c.e[u - 1])) : 3.0; };
                const auto together = [&](int k, int j) { return m > 2 ? survey_detail::correlation(c.y.data() + k * T + l, c.y.data() + j * T + l, m) : 0.0; };
                const double like = dot / std::sqrt(square);
                double spread = 0.0;                        // how well the amounts that the isotopes state agree, weighed by their shares
                for (size_t u = 0; u < static_cast<size_t>(K); ++u) spread += c.e[u] * std::abs(area[u] / std::max(c.e[u], 1e-9) - dot);
                Row row;
                row.minute = minute[static_cast<size_t>(c.a + t)]; row.first = minute[static_cast<size_t>(c.a + l)]; row.last = minute[static_cast<size_t>(c.a + r)];
                row.amount = c.three(c.top(t, near), 1.0);
                row.score = like * like * std::log1p(height);
                const std::array<double, 24> x = {
                    like, dot_top / std::sqrt(square_top), std::log1p(dot * lanes.cycle), std::log1p(height), std::log((height + 1.0) / (background + 1.0)),
                    area[K] / (area[0] + area[K]), area[K + 1] / (area[0] + area[K + 1]), together(0, 1), together(0, 2), together(1, 2),
                    mean, std::abs(mean), std::abs(mean1), std::sqrt(scatter / w0), std::log(half_width / (2.35482 * width)), n_both, n_first / m,
                    std::abs(2.0 * before / total - 1.0), 0.0, total / all, ratio_error(1), ratio_error(2), ratio_error(3), spread / dot};
                std::copy(x.begin(), x.end(), row.x.begin());
                rows.push_back(row);
                t = r;
            }
            std::stable_sort(rows.begin(), rows.end(), [](const Row& u, const Row& v) { return u.score > v.score; });
            for (size_t j = 0; j < rows.size(); ++j) rows[j].x[18] = static_cast<float>(std::log(rows[j].score / (j > 0 ? rows[0].score : rows.size() > 1 ? rows[1].score : 0.01 * rows[0].score)));
            if (rows.size() > static_cast<size_t>(most)) rows.resize(static_cast<size_t>(most));
        }
    }
    SurveyPeaks out;
    for (int64_t i = 0; i < n; ++i) {
        int32_t rank = 0;
        for (const Row& row : found[static_cast<size_t>(i)]) {
            out.request.push_back(static_cast<int32_t>(i)); out.rank.push_back(rank++);
            out.x.insert(out.x.end(), row.x.begin(), row.x.end());
            out.minute.push_back(row.minute); out.first.push_back(row.first); out.last.push_back(row.last); out.amount.push_back(row.amount);
        }
    }
    return out;
}

// Mass errors in ppm of all peaks within `window_ppm` of M in the survey scan nearest to the minute `lo` of every request.
inline std::vector<double> survey_errors(const SpectraRun& run, const std::vector<SurveyRequest>& ask, double window_ppm, double shift_ppm = 0.0) {
    const survey_detail::Lanes lanes(run);
    std::vector<double> out;
    for (const SurveyRequest& q : ask) {
        const SurveyScans::Lane* const lane = lanes.at(q.voltage);
        if (lane == nullptr || lane->minute.empty() || !std::isfinite(q.lo)) continue;
        const std::vector<float>& minute = lane->minute;
        size_t t = static_cast<size_t>(std::lower_bound(minute.begin(), minute.end(), static_cast<float>(q.lo)) - minute.begin());
        if (t == minute.size() || (t > 0 && q.lo - minute[t - 1] <= minute[t] - q.lo)) --t;
        const size_t s = static_cast<size_t>(lane->index[t]);
        const auto end = run.mz.begin() + run.offsets[s + 1];
        const double center = q.mz * (1.0 + 1e-6 * shift_ppm);
        const double half = 1e-6 * window_ppm * q.mz;
        for (auto p = std::lower_bound(run.mz.begin() + run.offsets[s], end, center - half); p != end && *p <= center + half; ++p) out.push_back(1e6 * (*p - q.mz) / q.mz);
    }
    return out;
}

// The peak to which the minute `lo` of every request belongs: from there the trace is climbed for as long as it rises. Rows of its minute, its amount (0 without
// a peak), the mass error of M in ppm, and its full width at half height, which is -1 if the peak reaches beyond the stretch that is read.
inline std::vector<double> survey_at(const SpectraRun& run, const std::vector<SurveyRequest>& ask, double tol_ppm, double shift_ppm, double sigma, [[maybe_unused]] int n_threads) {
    const int64_t n = static_cast<int64_t>(ask.size());
    std::vector<double> out(4 * ask.size(), 0.0);
    for (size_t i = 0; i < ask.size(); ++i) out[4 * i] = ask[i].lo;
    const survey_detail::Lanes lanes(run);
    if (lanes.cycle <= 0.0) return out;
    const double width = lanes.in_scans(sigma);
    const std::vector<double> shape = survey_detail::peak_shape(width);
    const int max_lane_scans = lanes.max_scans();
    const int near = (!std::isfinite(width) || width >= static_cast<double>(max_lane_scans)) ? max_lane_scans : (width <= 1.0 ? 1 : std::max(1, static_cast<int>(std::lround(width))));
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        survey_detail::Traces c;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 64)
#endif
        for (int64_t i = 0; i < n; ++i) {
            const SurveyRequest& q = ask[static_cast<size_t>(i)];
            const SurveyScans::Lane* const lane = lanes.at(q.voltage);
            if (lane == nullptr || !std::isfinite(q.lo)) continue;
            const std::vector<float>& minute = lane->minute;
            int from = 0, t = 0, T = 0;
            const auto time = [&](int k) { return static_cast<double>(minute[static_cast<size_t>(from + k)]); };
            const auto smooth = [&](int k) { return k >= 0 && k < T ? c.smooth[static_cast<size_t>(k)] : -1.0; };
            for (double reach = std::max(5.0 * sigma, 2.0 * lanes.cycle);; reach *= 2.0) {
                const auto [first, last] = survey_detail::stretch(minute, q.lo - reach, q.lo + reach);
                if (last <= first) break;
                from = first;
                c.read(run, *lane, q, first, last, tol_ppm, shift_ppm, shape);
                T = c.T; t = 0;
                while (t + 1 < T && std::abs(time(t + 1) - q.lo) < std::abs(time(t) - q.lo)) ++t;
                const int step = smooth(t - 1) > smooth(t + 1) ? -1 : 1;                         // uphill, on the steeper side
                while (smooth(t + step) > smooth(t)) t += step;
                if ((t > 0 || first == 0) && (t + 1 < T || last == static_cast<int>(minute.size()))) break;             // the top lies inside of what was read
            }
            if (T == 0 || !(smooth(t) > 0.0)) continue;
            const int top = c.top(t, near);
            const double half = 0.5 * c.three(top, 2.0);
            int l = top, r = top;
            while (l > 0 && c.three(l, 2.0) >= half) --l;
            while (r + 1 < T && c.three(r, 2.0) >= half) ++r;
            const auto cross = [&](int in, int beyond) {    // where the trace passes half of its height
                const double x = c.three(in, 2.0), z = c.three(beyond, 2.0);
                return time(in) + (x - half) / (x - z) * (time(beyond) - time(in));
            };
            double error = 0.0, weight = 0.0;
            for (int s = l; s <= r; ++s) { error += c.at(0, s) * c.ppm[static_cast<size_t>(s)]; weight += c.at(0, s); }
            double* const row = out.data() + 4 * i;
            row[0] = time(t);
            row[1] = c.three(top, 1.0);
            row[2] = weight > 0.0 ? error / weight : 0.0;
            row[3] = half > 0.0 && c.three(l, 2.0) < half && c.three(r, 2.0) < half ? cross(r - 1, r) - cross(l + 1, l) : -1.0;
        }
    }
    return out;
}

} // namespace cupella

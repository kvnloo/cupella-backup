#pragma once
// Fragment spectra of eluting peptides, for acquisitions that return to the same isolation window again and again.
//
// A DIA spectrum holds the fragments of everything inside a wide window. What belongs to one peptide follows its
// elution: for every b and y ion the chromatogram over the neighbouring spectra of the same window is split into a part
// that follows the common elution profile of the peptide's ions and a constant. The first part is the ion's amplitude.
#include "chemistry.hpp"
#include "mzml_reader.hpp"
#include "spectrum_model.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

// Previous and next fragment spectrum of the same isolation window, or -1.
struct WindowCycle {
    std::vector<int32_t> before, after;
    explicit WindowCycle(const SpectraRun& run) : before(static_cast<size_t>(run.n_spectra), -1), after(static_cast<size_t>(run.n_spectra), -1) {
        std::map<std::pair<int64_t, int64_t>, int32_t> last;
        const auto win_key = [](double v) noexcept -> int64_t {
            return std::isfinite(v) && std::abs(v) < 1e12 ? std::llround(v * 100.0) : -1;
        };
        for (int64_t s = 0; s < run.n_spectra; ++s) {
            const size_t u = static_cast<size_t>(s);
            if (run.ms_level[u] != 2) continue;
            const auto [at, fresh] = last.try_emplace({win_key(run.iso_lower[u]), win_key(run.iso_upper[u])}, static_cast<int32_t>(s));
            if (fresh) continue;
            before[u] = at->second;
            after[static_cast<size_t>(at->second)] = static_cast<int32_t>(s);
            at->second = static_cast<int32_t>(s);
        }
    }
};

struct ElutionSpectra {
    SpectraRun spectra;                 // one per match: its b and y ions at their exact m/z with their amplitudes
    std::vector<float> agreement;       // amplitude-weighted correlation of the ions with the common profile
    std::vector<float> profile;         // matches x (2 * reach + 1): common profile, highest value 1
};

// `reach`: neighbouring spectra on either side; `sigma`: expected width of an elution peak in spectra.
inline ElutionSpectra elution_spectra(const SpectraRun& run, const MatchBatch& b, const ResidueMasses& masses, const FragmentTolerance& tol, double lo, double hi,
                                      int reach, double sigma, [[maybe_unused]] int n_threads) {
    const WindowCycle cycle(run);
    const int width = 2 * reach + 1;
    ElutionSpectra out;
    out.agreement.assign(static_cast<size_t>(b.n), 0.0f);
    out.profile.assign(static_cast<size_t>(b.n) * static_cast<size_t>(width), 0.0f);
    std::vector<std::vector<std::pair<double, float>>> found(static_cast<size_t>(b.n));
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        spectrum_model::Peptide p;
        std::vector<double> mz, y, profile(static_cast<size_t>(width)), centred(static_cast<size_t>(width)), amplitude, correlation;
        std::vector<int32_t> scan(static_cast<size_t>(width));
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 32)
#endif
        for (int64_t i = 0; i < b.n; ++i) {
            if (!p.load(b, i, masses)) continue;
            mz.clear();
            spectrum_model::for_each_ion(p, [&](const spectrum_model::Ion& ion) { if (ion.loss == 0 && ion.mz >= lo && ion.mz <= hi) mz.push_back(ion.mz); });
            if (mz.empty()) continue;
            std::fill(scan.begin(), scan.end(), -1);
            scan[static_cast<size_t>(reach)] = b.spec[i];
            for (int k = 1; k <= reach; ++k) {
                const int32_t left = scan[static_cast<size_t>(reach - k + 1)], right = scan[static_cast<size_t>(reach + k - 1)];
                if (left >= 0) scan[static_cast<size_t>(reach - k)] = cycle.before[static_cast<size_t>(left)];
                if (right >= 0) scan[static_cast<size_t>(reach + k)] = cycle.after[static_cast<size_t>(right)];
            }
            // Chromatograms, each around its mean over the spectra that exist
            const size_t n = mz.size(), w = static_cast<size_t>(width);
            y.assign(n * w, 0.0);
            double n_scans = 0.0;
            for (size_t t = 0; t < w; ++t) {
                if (scan[t] < 0) continue;
                n_scans += 1.0;
                const size_t s = static_cast<size_t>(scan[t]);
                const double *first = run.mz.data() + run.offsets[s], *last = run.mz.data() + run.offsets[s + 1];
                for (size_t f = 0; f < n; ++f) {
                    const double at = tol.centre(mz[f]), half = tol.half_width(at);
                    float best = 0.0f;
                    for (const double* q = std::lower_bound(first, last, at - half); q != last && *q <= at + half; ++q) {
                        const float v = run.intensity[static_cast<size_t>(q - run.mz.data())];
                        if (std::isfinite(v) && v > best) best = v;
                    }
                    y[f * w + t] = static_cast<double>(best);
                }
            }
            const auto centre = [&](const double* v, double* c) {
                double mean = 0.0;
                for (size_t t = 0; t < w; ++t) if (scan[t] >= 0) mean += v[t];
                mean /= n_scans;
                double square = 0.0;
                for (size_t t = 0; t < w; ++t) { c[t] = scan[t] >= 0 ? v[t] - mean : 0.0; square += c[t] * c[t]; }
                return std::sqrt(square);
            };
            amplitude.assign(n, 0.0); correlation.assign(n, 0.0);
            std::vector<double> raw(y), norm(n);
            for (size_t f = 0; f < n; ++f) norm[f] = centre(raw.data() + f * w, y.data() + f * w);
            for (size_t t = 0; t < w; ++t) { const double d = (static_cast<double>(t) - reach) / sigma; profile[t] = scan[t] >= 0 ? std::exp(-0.5 * d * d) : 0.0; }
            // The profile starts as a peak at the apex and becomes the mean chromatogram of the ions that follow it.
            for (int round = 0; round < 4; ++round) {
                const double size = centre(profile.data(), centred.data());
                if (!(size > 0.0)) break;
                for (size_t f = 0; f < n; ++f) {
                    double dot = 0.0;
                    for (size_t t = 0; t < w; ++t) dot += y[f * w + t] * centred[t];
                    correlation[f] = norm[f] > 0.0 ? std::clamp(dot / (norm[f] * size), 0.0, 1.0) : 0.0;
                    amplitude[f] = std::max(0.0, dot / (size * size));
                }
                if (round == 3) break;
                std::fill(profile.begin(), profile.end(), 0.0);
                for (size_t f = 0; f < n; ++f) {
                    if (!(correlation[f] > 0.0)) continue;
                    const double weight = correlation[f] * correlation[f] / norm[f];
                    for (size_t t = 0; t < w; ++t) profile[t] += weight * raw[f * w + t];
                }
                const double top = *std::max_element(profile.begin(), profile.end());
                if (!(top > 0.0)) break;
                for (double& v : profile) v /= top;
            }
            double all = 0.0, along = 0.0;
            auto& list = found[static_cast<size_t>(i)];
            for (size_t f = 0; f < n; ++f) {
                all += amplitude[f]; along += amplitude[f] * correlation[f];
                if (amplitude[f] > 0.0) list.emplace_back(mz[f], static_cast<float>(amplitude[f]));
            }
            std::sort(list.begin(), list.end());
            out.agreement[static_cast<size_t>(i)] = all > 0.0 ? static_cast<float>(along / all) : 0.0f;
            for (size_t t = 0; t < w; ++t) out.profile[static_cast<size_t>(i) * w + t] = static_cast<float>(profile[t]);
        }
    }
    SpectraRun& r = out.spectra;
    r.offsets.push_back(0);
    for (int64_t i = 0; i < b.n; ++i) {
        for (const auto& [m, v] : found[static_cast<size_t>(i)]) { r.mz.push_back(m); r.intensity.push_back(v); }
        r.offsets.push_back(static_cast<int64_t>(r.mz.size()));
        r.scan_num.push_back(static_cast<int32_t>(i)); r.ms_level.push_back(2);
        r.rt_min.push_back(run.rt_min[static_cast<size_t>(b.spec[i])]);
        r.precursor_mz.push_back(0.0); r.iso_target.push_back(0.0); r.iso_lower.push_back(0.0); r.iso_upper.push_back(0.0); r.precursor_charge.push_back(b.charge[i]); r.parent_spec_idx.push_back(-1);
    }
    r.n_spectra = b.n;
    return out;
}

// The spectra of several runs one after another.
inline SpectraRun join_runs(const std::vector<const SpectraRun*>& runs) {
    SpectraRun out;
    out.offsets.push_back(0);
    const auto add = [](auto& to, const auto& from) { to.insert(to.end(), from.begin(), from.end()); };
    for (const SpectraRun* r : runs) {
        const int64_t base = out.offsets.back();
        for (size_t s = 1; s < r->offsets.size(); ++s) out.offsets.push_back(base + r->offsets[s]);
        add(out.mz, r->mz); add(out.intensity, r->intensity); add(out.scan_num, r->scan_num); add(out.ms_level, r->ms_level); add(out.rt_min, r->rt_min);
        add(out.precursor_mz, r->precursor_mz); add(out.iso_target, r->iso_target); add(out.iso_lower, r->iso_lower); add(out.iso_upper, r->iso_upper); add(out.precursor_charge, r->precursor_charge);
        const int64_t spec_base = out.n_spectra;
        if (r->parent_spec_idx.size() == static_cast<size_t>(r->n_spectra)) {
            for (int32_t p : r->parent_spec_idx) out.parent_spec_idx.push_back(p >= 0 ? static_cast<int32_t>(spec_base + p) : -1);
        } else {
            out.parent_spec_idx.insert(out.parent_spec_idx.end(), static_cast<size_t>(r->n_spectra), -1);
        }
        out.n_spectra += r->n_spectra;
    }
    return out;
}

} // namespace cupella

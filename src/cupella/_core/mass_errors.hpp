#pragma once
// Mass errors of the peaks next to the ions of given matches.
#include "chemistry.hpp"
#include "mzml_reader.hpp"
#include "spectrum_model.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cupella {

// For every b and y ion of every match the strongest peak within the tolerance: m/z of the ion, and observed minus
// expected m/z.
struct MassErrors {
    std::vector<double> mz;
    std::vector<double> error;
};

inline MassErrors fragment_mass_errors(const SpectraRun& run, const MatchBatch& b, const ResidueMasses& masses, double tol_ppm, double tol_da) {
    MassErrors out;
    spectrum_model::Peptide p;
    const double* mz = run.mz.data();
    for (int64_t i = 0; i < b.n; ++i) {
        if (!p.load(b, i, masses)) continue;
        const int64_t first = run.offsets[static_cast<size_t>(b.spec[i])], last = run.offsets[static_cast<size_t>(b.spec[i]) + 1];
        spectrum_model::for_each_ion(p, [&](const spectrum_model::Ion& ion) {
            const double half = std::max(tol_da, ion.mz * tol_ppm * 1e-6);
            int64_t best = -1;
            float best_v = 0.0f;
            for (int64_t q = std::lower_bound(mz + first, mz + last, ion.mz - half) - mz; q < last && mz[q] <= ion.mz + half; ++q) {
                const float v = run.intensity[static_cast<size_t>(q)];
                if (std::isfinite(v) && v > best_v) { best_v = v; best = q; }
            }
            if (best < 0) return;
            out.mz.push_back(ion.mz);
            out.error.push_back(mz[best] - ion.mz);
        });
    }
    return out;
}

} // namespace cupella

#pragma once
// Is a precursor in this run? What the other runs of the experiment say, before its own evidence is looked at.
//
// Besides what its protein suggests for every run, a precursor has a tendency of its own to be seen: some ionize well, others
// hardly. Its log odds in a run are those from the protein plus this effect, which is the same in all runs. The law of the effect
// is learned from all precursors without assuming a shape. The prior of a precursor in a run is then its expected rate given the
// evidence of its target in the OTHER runs. A target and its decoys share it: a precursor that is absent from the run wins
// there no more often than any of its decoys, however often it was seen elsewhere.
//
// The runs are taken in one after the other, and all that is kept of them is how likely each effect makes what they show of a
// precursor. So the memory does not grow with their number. What a run shows itself is taken out again when its prior is asked for.
#include "prior_core.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace cupella {

inline double log_one_plus_exp(double x) { return x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }

class RunsPrior {
public:
    std::vector<double> effect, law;    // the grid of effects and the share of precursors at each

    explicit RunsPrior(int64_t precursors) : n(std::max<int64_t>(0, precursors)) {
        const double reach = std::log(static_cast<double>(std::max<int64_t>(2, n)));
        K = static_cast<size_t>(std::ceil(4.0 * reach)) + 1;            // two effects per unit of log odds
        for (size_t k = 0; k < K; ++k) effect.push_back(-reach + 2.0 * reach * static_cast<double>(k) / static_cast<double>(K - 1));
        law.assign(K, 1.0 / static_cast<double>(K));
        sum.assign(static_cast<size_t>(n) * K, 0.0);
    }
    int64_t size() const noexcept { return n; }

    // What one run shows. protein: log odds of every precursor there from its protein. ratio: log likelihood ratio of its target's
    // best peak, minus infinity without one. searched: 0 if the run did not look for it.
    void add(const double* protein, const double* ratio, const uint8_t* searched, int n_threads) {
        each(n_threads, [&](int64_t i, std::vector<double>& own) {
            shown(protein[i], ratio[i], searched[i] != 0, own);
            double* const to = sum.data() + static_cast<size_t>(i) * K;
            for (size_t k = 0; k < K; ++k) to[k] += own[k];
        });
    }

    void learn(int n_threads) {
        if (n < 1) return;
        std::vector<float> like(sum.size());
        each(n_threads, [&](int64_t i, std::vector<double>&) {
            const double* const from = sum.data() + static_cast<size_t>(i) * K;
            const double top = *std::max_element(from, from + K);
            for (size_t k = 0; k < K; ++k) like[static_cast<size_t>(i) * K + k] = static_cast<float>(std::exp(from[k] - top));
        });
        RateLaw found;
        found.rate = effect;
        learn_law(found, like, std::vector<double>(static_cast<size_t>(n), 1.0), n_threads);
        law = found.law;
    }

    // The prior log odds of every precursor in one of the runs that were added, given what the others show.
    std::vector<double> log_odds(const double* protein, const double* ratio, const uint8_t* searched, int n_threads) const {
        std::vector<double> out(static_cast<size_t>(n));
        each(n_threads, [&](int64_t i, std::vector<double>& own) {
            shown(protein[i], ratio[i], searched[i] != 0, own);
            const double* const all = sum.data() + static_cast<size_t>(i) * K;
            double top = -std::numeric_limits<double>::infinity(), yes = 0.0, no = 0.0;
            for (size_t k = 0; k < K; ++k) if (law[k] > 0.0) top = std::max(top, all[k] - own[k]);
            for (size_t k = 0; k < K; ++k) {
                if (law[k] <= 0.0) continue;
                const double eta = protein[i] + effect[k], w = law[k] * std::exp(all[k] - own[k] - top);
                yes += w / (1.0 + std::exp(-eta));
                no += w / (1.0 + std::exp(eta));
            }
            out[static_cast<size_t>(i)] = std::log(std::max(1e-300, yes)) - std::log(std::max(1e-300, no));
        });
        return out;
    }

private:
    int64_t n;
    size_t K;
    std::vector<double> sum;            // precursors x effects: log likelihood of all that the runs have shown

    void shown(double protein, double ratio, bool searched, std::vector<double>& own) const {
        for (size_t k = 0; k < K; ++k) {
            const double odds = protein + effect[k];
            own[k] = searched ? log_one_plus_exp(odds + ratio) - log_one_plus_exp(odds) : 0.0;
        }
    }

    template <typename F>
    void each([[maybe_unused]] int n_threads, F&& f) const {
#ifdef _OPENMP
        #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
        {
            std::vector<double> own(K);
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int64_t i = 0; i < n; ++i) f(i, own);
        }
    }
};

} // namespace cupella

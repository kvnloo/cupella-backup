#pragma once
// Is a precursor in this run? What the other runs of the experiment say, before its own evidence is looked at.
//
// Besides what its protein suggests for every run, a precursor has a tendency of its own to be seen: some ionize well, others
// hardly. Donor runs are weighted by their label-free first-look presence correlation with the query run, so homogeneous replicates
// pool at full strength while opposite-condition runs in imbalanced multi-condition cohorts do not invert absent vs present markers.
#include "prior_core.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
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
        RunSnap snap;
        snap.protein.resize(static_cast<size_t>(n));
        snap.ratio.resize(static_cast<size_t>(n));
        snap.searched.resize(static_cast<size_t>(n));
        snap.pres.resize(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            snap.protein[static_cast<size_t>(i)] = static_cast<float>(protein[i]);
            snap.ratio[static_cast<size_t>(i)] = static_cast<float>(ratio[i]);
            snap.searched[static_cast<size_t>(i)] = searched[i] != 0 ? 1 : 0;
            snap.pres[static_cast<size_t>(i)] = static_cast<float>(presence_prob(protein[i], ratio[i], searched[i] != 0));
        }
        snap.hash = hash_snap(snap);
        runs_.push_back(std::move(snap));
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

    // The prior log odds of every precursor in one of the runs that were added, given what the similar other runs show.
    std::vector<double> log_odds(const double* protein, const double* ratio, const uint8_t* searched, int n_threads) const {
        std::vector<double> out(static_cast<size_t>(n));
        if (n < 1) return out;
        std::vector<double> q_pres(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) q_pres[static_cast<size_t>(i)] = presence_prob(protein[i], ratio[i], searched[i] != 0);

        // Identify one exact self-match among added runs (leave-one-run-out) and compute canonical donor similarity weights.
        int self_idx = -1;
        for (size_t r = 0; r < runs_.size(); ++r) {
            bool same = true;
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t s = searched[i] != 0 ? 1 : 0;
                if (runs_[r].searched[static_cast<size_t>(i)] != s) { same = false; break; }
                const float pf = static_cast<float>(protein[i]), rf = static_cast<float>(ratio[i]);
                if (std::isnan(pf) ? !std::isnan(runs_[r].protein[static_cast<size_t>(i)]) : (runs_[r].protein[static_cast<size_t>(i)] != pf)) { same = false; break; }
                if (std::isnan(rf) ? !std::isnan(runs_[r].ratio[static_cast<size_t>(i)]) : (runs_[r].ratio[static_cast<size_t>(i)] != rf)) { same = false; break; }
            }
            if (same) { self_idx = static_cast<int>(r); break; }
        }

        // Compute centered Pearson similarity (with raw cosine fallback for degenerate constant presence vectors) against each donor run.
        struct Donor { size_t idx; double w; uint64_t h; };
        std::vector<Donor> donors;
        donors.reserve(runs_.size());
        for (size_t r = 0; r < runs_.size(); ++r) {
            if (static_cast<int>(r) == self_idx) continue;
            const auto& d = runs_[r];
            double cnt = 0.0, sx = 0.0, sy = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                if (searched[i] != 0 && d.searched[static_cast<size_t>(i)] != 0) {
                    sx += q_pres[static_cast<size_t>(i)];
                    sy += static_cast<double>(d.pres[static_cast<size_t>(i)]);
                    cnt += 1.0;
                }
            }
            if (cnt < 2.0) continue;
            const double mx = sx / cnt, my = sy / cnt;
            double vxx = 0.0, vyy = 0.0, vxy = 0.0, dot = 0.0, nx2 = 0.0, ny2 = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                if (searched[i] != 0 && d.searched[static_cast<size_t>(i)] != 0) {
                    const double xv = q_pres[static_cast<size_t>(i)], yv = static_cast<double>(d.pres[static_cast<size_t>(i)]);
                    const double dx = xv - mx, dy = yv - my;
                    vxx += dx * dx; vyy += dy * dy; vxy += dx * dy;
                    dot += xv * yv; nx2 += xv * xv; ny2 += yv * yv;
                }
            }
            double sim = 0.0;
            if (vxx > 1e-12 * cnt && vyy > 1e-12 * cnt) {
                sim = std::max(0.0, vxy / std::sqrt(vxx * vyy));
            } else if (nx2 > 1e-12 && ny2 > 1e-12) {
                sim = std::max(0.0, dot / std::sqrt(nx2 * ny2));
            }
            if (sim > 0.0) donors.push_back({r, sim, d.hash});
        }
        // Keep continuous similarity weights dn.w = sim directly in [0, 1] (zero r=0 cliff),
        // sorted canonically by (hash, w) for bit-exact run-order invariance.
        std::sort(donors.begin(), donors.end(), [](const Donor& a, const Donor& b) {
            return a.h != b.h ? a.h < b.h : a.w < b.w;
        });

        each(n_threads, [&](int64_t i, std::vector<double>& own) {
            std::vector<double> acc(K, 0.0);
            for (const auto& dn : donors) {
                const auto& d = runs_[dn.idx];
                if (d.searched[static_cast<size_t>(i)] == 0) continue;
                shown(static_cast<double>(d.protein[static_cast<size_t>(i)]), static_cast<double>(d.ratio[static_cast<size_t>(i)]), true, own);
                for (size_t k = 0; k < K; ++k) acc[k] += dn.w * own[k];
            }
            double top = -std::numeric_limits<double>::infinity(), yes = 0.0, no = 0.0;
            for (size_t k = 0; k < K; ++k) if (law[k] > 0.0) top = std::max(top, acc[k]);
            for (size_t k = 0; k < K; ++k) {
                if (law[k] <= 0.0) continue;
                const double eta = protein[i] + effect[k], w = law[k] * std::exp(acc[k] - top);
                yes += w / (1.0 + std::exp(-eta));
                no += w / (1.0 + std::exp(eta));
            }
            out[static_cast<size_t>(i)] = std::log(std::max(1e-300, yes)) - std::log(std::max(1e-300, no));
        });
        return out;
    }

private:
    struct RunSnap {
        std::vector<float> protein, ratio, pres;
        std::vector<uint8_t> searched;
        uint64_t hash = 0;
    };
    int64_t n;
    size_t K;
    std::vector<double> sum;            // precursors x effects: log likelihood of all that the runs have shown
    std::vector<RunSnap> runs_;

    static double presence_prob(double protein, double ratio, bool searched) noexcept {
        if (!searched || !std::isfinite(protein)) return 0.0;
        if (!std::isfinite(ratio)) return ratio > 0.0 ? 1.0 : 0.0;
        const double z = std::clamp(protein + ratio, -40.0, 40.0);
        return z >= 0.0 ? 1.0 / (1.0 + std::exp(-z)) : std::exp(z) / (1.0 + std::exp(z));
    }

    static uint64_t hash_snap(const RunSnap& s) noexcept {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (size_t i = 0; i < s.searched.size(); ++i) {
            uint32_t bits = 0;
            const float v = s.pres[i];
            std::memcpy(&bits, &v, sizeof(bits));
            h = (h ^ (static_cast<uint64_t>(bits) << 1 | static_cast<uint64_t>(s.searched[i]))) * 0x100000001B3ULL;
        }
        return h;
    }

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

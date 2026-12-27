#pragma once
// What the other peptides of its proteins say about a peptide, before its own evidence is looked at.
//
// Every protein has a rate at which its peptides are seen. The law of these rates in the sample is learned from the
// sample itself, without assuming a shape: weights on a grid of rates that make the evidence of all proteins likeliest.
// The prior of a peptide is the expected rate of its protein given the evidence of all OTHER peptides. A target and its
// decoys share this value, and it is driven strictly by label-free winning peptide scores (never target-only indicators),
// so counting decoys stays exact even across shared-peptide cycles.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

struct RateLaw {
    std::vector<double> rate, absent_prob, absent;  // grid rates, (1 - rate) without cancellation, log(1 - rate)
    std::vector<double> law;                        // share of proteins at each rate
    int iterations = 0;
};

// From less than one peptide of the whole search space to all but one, two rates per unit of log odds.
inline RateLaw rate_grid(int64_t n_peptides) {
    RateLaw out;
    const double reach = std::log(static_cast<double>(std::max<int64_t>(2, n_peptides)));
    const size_t K = static_cast<size_t>(std::ceil(4.0 * reach)) + 1;
    out.rate.reserve(K);
    out.absent_prob.reserve(K);
    out.absent.reserve(K);
    for (size_t k = 0; k < K; ++k) {
        const double eta = -reach + 2.0 * reach * static_cast<double>(k) / static_cast<double>(K - 1);
        out.rate.push_back(1.0 / (1.0 + std::exp(-eta)));
        out.absent_prob.push_back(1.0 / (1.0 + std::exp(eta)));
        out.absent.push_back(eta > 0.0 ? (-eta - std::log1p(std::exp(-eta))) : -std::log1p(std::exp(eta)));
    }
    return out;
}

// The law that makes the evidence of all proteins likeliest. like[g * K + k]: likelihood of row g at rate k, up to a factor of its
// own; weight[g]: number of proteins it stands for. Always resets to uniform so support points zeroed on an earlier BP sweep revive cleanly.
template <class T>
inline void learn_law(RateLaw& r, const std::vector<T>& like, const std::vector<double>& weight, [[maybe_unused]] int n_threads) {
    const size_t K = r.rate.size(), R = weight.size();
    const double n_known = std::accumulate(weight.begin(), weight.end(), 0.0);
    r.law.assign(K, 1.0 / static_cast<double>(K));
    if (n_known < 1.0) return;
    constexpr size_t kBlock = 1024;             // fixed blocks: the sums do not depend on the number of threads
    const int64_t blocks = static_cast<int64_t>((R + kBlock - 1) / kBlock);
    std::vector<double> part(static_cast<size_t>(blocks) * K);
    for (r.iterations = 1; r.iterations <= 1000; ++r.iterations) {
        std::fill(part.begin(), part.end(), 0.0);
#ifdef _OPENMP
        #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(static)
#endif
        for (int64_t b = 0; b < blocks; ++b) {
            double* s = part.data() + static_cast<size_t>(b) * K;
            for (size_t g = static_cast<size_t>(b) * kBlock; g < std::min(R, (static_cast<size_t>(b) + 1) * kBlock); ++g) {
                const T* l = like.data() + g * K;
                double all = 0.0;
                for (size_t k = 0; k < K; ++k) all += l[k] * r.law[k];
                const double share = weight[g] / std::max(1e-300, all);
                for (size_t k = 0; k < K; ++k) s[k] += l[k] * share;
            }
        }
        double moved = 0.0;
        for (size_t k = 0; k < K; ++k) {
            double s = 0.0;
            for (int64_t b = 0; b < blocks; ++b) s += part[static_cast<size_t>(b) * K + k];
            const double next = r.law[k] * s / n_known;
            moved += std::abs(next - r.law[k]);
            r.law[k] = next;
        }
        if (moved < 1e-3) break;                // less than one protein in a thousand has changed its place
    }
}

struct ProteinPrior {
    std::vector<double> log_odds;       // per peptide, clamped to [-40, +40]
    RateLaw law;
    int sweeps = 0;
};

// Peptide p occurs in protein[offset[p]] ... protein[offset[p + 1] - 1]. `factor`: Bayes factor of its peptide being in the sample against
// not; 0 for a peptide without any evidence. Peptides that were searched and left no trace need not be listed: searched[g] peptides
// of protein g were searched, and n_searched in all.
inline ProteinPrior protein_prior(int64_t n_peptides, const int64_t* peptide_offset, const int32_t* peptide_protein, const double* factor, int32_t n_proteins, const int64_t* searched, int64_t n_searched,
                                  [[maybe_unused]] int n_threads) {
    constexpr double kLimit = 40.0;
    ProteinPrior out;
    out.log_odds.assign(static_cast<size_t>(n_peptides), 0.0);
    if (n_peptides < 1 || n_proteins < 1) return out;
    out.law = rate_grid(n_searched);
    const std::vector<double>& rate = out.law.rate;
    const std::vector<double>& absent_prob = out.law.absent_prob;
    const size_t K = rate.size(), P = static_cast<size_t>(n_proteins);

    // First deduplicate per-peptide protein lists, then merge identical proteins ONLY when all their
    // searched peptides are explicitly listed (listed_count[g] == searched[g]) so sparse sharded spaces
    // never falsely collapse distinct proteins that happen to share their hit peptides.
    std::vector<int64_t> offset(static_cast<size_t>(n_peptides) + 1, 0);
    std::vector<int32_t> protein, same(P);
    {
        std::vector<int64_t> clean_off(static_cast<size_t>(n_peptides) + 1, 0);
        std::vector<int32_t> clean_prot;
        clean_prot.reserve(static_cast<size_t>(peptide_offset[n_peptides]));
        for (int64_t p = 0; p < n_peptides; ++p) {
            const auto from = static_cast<std::ptrdiff_t>(clean_prot.size());
            for (int64_t q = peptide_offset[p]; q < peptide_offset[p + 1]; ++q) clean_prot.push_back(peptide_protein[q]);
            std::sort(clean_prot.begin() + from, clean_prot.end());
            clean_prot.erase(std::unique(clean_prot.begin() + from, clean_prot.end()), clean_prot.end());
            clean_off[static_cast<size_t>(p) + 1] = static_cast<int64_t>(clean_prot.size());
        }

        struct Peptides { uint64_t a = 0, b = 0; int64_t n = 0; bool operator==(const Peptides&) const = default; };
        const auto mix = [](uint64_t x) { x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL; x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL; return x ^ (x >> 31); };
        const auto hash = [&](const Peptides& k) { return static_cast<size_t>(mix(k.a ^ mix(k.b + static_cast<uint64_t>(k.n)))); };
        std::vector<Peptides> of(P);
        std::vector<int64_t> listed_count(P, 0);
        for (int64_t p = 0; p < n_peptides; ++p)
            for (int64_t q = clean_off[static_cast<size_t>(p)]; q < clean_off[static_cast<size_t>(p) + 1]; ++q) {
                const size_t g = static_cast<size_t>(clean_prot[static_cast<size_t>(q)]);
                Peptides& k = of[g];
                k.a += mix(static_cast<uint64_t>(p) + 0x9E3779B97F4A7C15ULL);
                k.b += mix(static_cast<uint64_t>(p) + 0xD6E8FEB86659FD93ULL);
                ++listed_count[g];
            }
        std::unordered_map<Peptides, int32_t, decltype(hash)> seen(1024, hash);
        for (size_t g = 0; g < P; ++g) {
            same[g] = static_cast<int32_t>(g);
            if (listed_count[g] == 0 || listed_count[g] != searched[g]) continue;
            of[g].n = searched[g];
            same[g] = seen.emplace(of[g], same[g]).first->second;
        }
        protein.reserve(clean_prot.size());
        for (int64_t p = 0; p < n_peptides; ++p) {
            const auto from = static_cast<std::ptrdiff_t>(protein.size());
            for (int64_t q = clean_off[static_cast<size_t>(p)]; q < clean_off[static_cast<size_t>(p) + 1]; ++q)
                protein.push_back(same[static_cast<size_t>(clean_prot[static_cast<size_t>(q)])]);
            std::sort(protein.begin() + from, protein.end());
            protein.erase(std::unique(protein.begin() + from, protein.end()), protein.end());
            offset[static_cast<size_t>(p) + 1] = static_cast<int64_t>(protein.size());
        }
    }
    const size_t links = protein.size();
    // One row for every protein with evidence, and one for all proteins without that had the same number of peptides searched.
    struct Row { int64_t first = 0, shared = 0, last = 0, unseen = 0; };
    std::vector<int64_t> alone(P, 0), all(P, 0);
    for (size_t p = 0; p < static_cast<size_t>(n_peptides); ++p)
        if (factor[p] > 0.0) for (int64_t q = offset[p]; q < offset[p + 1]; ++q) {
            const size_t g = static_cast<size_t>(protein[static_cast<size_t>(q)]);
            ++all[g];
            if (offset[p + 1] - offset[p] == 1) ++alone[g];
        }
    std::vector<Row> rows;
    std::vector<double> weight;
    std::vector<int32_t> row_of(P);
    std::unordered_map<int64_t, int32_t> silent;
    int64_t at = 0;
    for (size_t g = 0; g < P; ++g) {
        row_of[g] = static_cast<int32_t>(rows.size());
        if (same[g] != static_cast<int32_t>(g)) continue;
        if (all[g] == 0) {
            const auto [it, fresh] = silent.emplace(searched[g], row_of[g]);
            row_of[g] = it->second;
            if (!fresh) { if (searched[g] > 0) weight[static_cast<size_t>(it->second)] += 1.0; continue; }
        }
        rows.push_back({at, at + alone[g], at + all[g], std::max<int64_t>(0, searched[g] - all[g])});
        weight.push_back(all[g] > 0 || searched[g] > 0 ? 1.0 : 0.0);
        at += all[g];
    }
    const size_t R = rows.size();
    std::vector<int64_t> link(static_cast<size_t>(at));
    std::vector<double> evidence(links);
    {
        std::vector<int64_t> own(R), also(R);
        for (size_t u = 0; u < R; ++u) { own[u] = rows[u].first; also[u] = rows[u].shared; }
        for (int64_t p = 0; p < n_peptides; ++p)
            for (int64_t q = offset[p]; q < offset[p + 1]; ++q) {
                evidence[static_cast<size_t>(q)] = factor[p];
                if (factor[p] > 0.0) {
                    const size_t u = static_cast<size_t>(row_of[static_cast<size_t>(protein[static_cast<size_t>(q)])]);
                    link[static_cast<size_t>((offset[p + 1] - offset[p] == 1 ? own : also)[u]++)] = q;
                }
            }
    }
    std::vector<int64_t> several;               // shared peptides with evidence
    double messages = 0.0;
    for (int64_t p = 0; p < n_peptides; ++p)
        if (factor[p] > 0.0 && offset[p + 1] - offset[p] > 1) {
            several.push_back(p);
            messages += static_cast<double>(offset[p + 1] - offset[p]);
        }
    std::vector<double> base(R * K), like(R * K), of_unseen(R, 0.0), expected(links, 0.0), other(links, 0.0), next(links, 0.0);
    const auto term = [&](size_t k, size_t q) {
        const double without = absent_prob[k] * (1.0 - other[q]);
        return without + (1.0 - without) * evidence[q];
    };
    // Expected rate under the likelihood `like(k)`.
    const auto mean_rate = [&](const auto& likelihood) {
        double yes = 0.0, no = 0.0;
        for (size_t k = 0; k < K; ++k) {
            const double w = out.law.law[k] * likelihood(k);
            yes += w * rate[k];
            no += w * absent_prob[k];
        }
        return yes / std::max(1e-300, yes + no);
    };
    // The same for a protein once the evidence of one of its peptides is taken out.
    const auto without = [&](size_t u, size_t q) {
        const double* l = like.data() + u * K;
        return mean_rate([&](size_t k) { return l[k] / std::max(1e-300, term(k, q)); });
    };
#ifdef _OPENMP
    #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(dynamic, 256)
#endif
    for (int64_t g = 0; g < static_cast<int64_t>(R); ++g) {
        const Row& w = rows[static_cast<size_t>(g)];
        for (size_t k = 0; k < K; ++k) {
            double s = static_cast<double>(w.unseen) * out.law.absent[k];
            for (int64_t i = w.first; i < w.shared; ++i) s += std::log(std::max(1e-300, term(k, static_cast<size_t>(link[static_cast<size_t>(i)]))));
            base[static_cast<size_t>(g) * K + k] = s;
        }
    }
    for (out.sweeps = 1; out.sweeps <= 100; ++out.sweeps) {
#ifdef _OPENMP
        #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(dynamic, 256)
#endif
        for (int64_t g = 0; g < static_cast<int64_t>(R); ++g) {
            const Row& w = rows[static_cast<size_t>(g)];
            double* l = like.data() + static_cast<size_t>(g) * K;
            double top = -std::numeric_limits<double>::infinity();
            for (size_t k = 0; k < K; ++k) {
                double s = base[static_cast<size_t>(g) * K + k];
                for (int64_t i = w.shared; i < w.last; ++i) s += std::log(std::max(1e-300, term(k, static_cast<size_t>(link[static_cast<size_t>(i)]))));
                l[k] = s;
                top = std::max(top, s);
            }
            for (size_t k = 0; k < K; ++k) l[k] = std::exp(l[k] - top);
        }
        learn_law(out.law, like, weight, n_threads);
#ifdef _OPENMP
        #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(dynamic, 256)
#endif
        for (int64_t g = 0; g < static_cast<int64_t>(R); ++g)
            for (int64_t i = rows[static_cast<size_t>(g)].shared; i < rows[static_cast<size_t>(g)].last; ++i) {
                const size_t q = static_cast<size_t>(link[static_cast<size_t>(i)]);
                expected[q] = without(static_cast<size_t>(g), q);
            }
        double moved = 0.0;
        for (int64_t p : several)
            for (int64_t q = offset[p]; q < offset[p + 1]; ++q) {
                double log_none = 0.0;
                for (int64_t h = offset[p]; h < offset[p + 1]; ++h)
                    if (h != q) log_none += std::log1p(-std::clamp(expected[static_cast<size_t>(h)], 0.0, 1.0 - 1e-15));
                const double other_new = -std::expm1(log_none);
                const double before = other[static_cast<size_t>(q)];
                next[static_cast<size_t>(q)] = out.sweeps == 1 ? other_new : 0.5 * (before + other_new);
                moved += std::abs(next[static_cast<size_t>(q)] - before);
            }
        if (moved <= 1e-3 * messages) break;    // less than one shared peptide in a thousand would find another explanation
        std::swap(other, next);
    }
    const double anywhere = mean_rate([](size_t) { return 1.0; });      // of a protein of which nothing is known
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 256)
#endif
        for (int64_t g = 0; g < static_cast<int64_t>(R); ++g) {
            const Row& w = rows[static_cast<size_t>(g)];
            const double* l = like.data() + static_cast<size_t>(g) * K;
            of_unseen[static_cast<size_t>(g)] = mean_rate([&](size_t k) { return w.unseen > 0 ? l[k] / absent_prob[k] : l[k]; });
            for (int64_t i = w.first; i < w.shared; ++i) {
                const size_t q = static_cast<size_t>(link[static_cast<size_t>(i)]);
                expected[q] = without(static_cast<size_t>(g), q);
            }
        }
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t p = 0; p < n_peptides; ++p) {
            double lo = 0.0;
            if (offset[p] == offset[p + 1]) {
                const double log_none = std::log1p(-std::clamp(anywhere, 0.0, 1.0 - 1e-15));
                const double there = -std::expm1(log_none);
                lo = std::log(std::max(1e-300, there)) - log_none;
            } else {
                double log_none = 0.0;
                for (int64_t q = offset[p]; q < offset[p + 1]; ++q) {
                    const double ep = factor[p] > 0.0 ? expected[static_cast<size_t>(q)] : of_unseen[static_cast<size_t>(row_of[static_cast<size_t>(protein[static_cast<size_t>(q)])])];
                    log_none += std::log1p(-std::clamp(ep, 0.0, 1.0 - 1e-15));
                }
                const double there = -std::expm1(log_none);
                lo = std::log(std::max(1e-300, there)) - log_none;
            }
            out.log_odds[static_cast<size_t>(p)] = std::clamp(lo, -kLimit, kLimit);
        }
    }
    return out;
}

// How much likelier a score is for a peptide that is there than for one that is not, learned from targets and decoys whose
// prior probabilities differ. A row whose peptide has prior probability p = sigmoid(log_odds) is a target against a decoy with
// odds (1 + p L) / m (multiple spectra per peptide, `single = false`) or ((1 - p) + p L) / m (one row per candidate, `single = true`).
// Nothing is assumed of L but that it grows with the score: maximum likelihood by pooling neighbours.
struct ScoreRatio {
    std::vector<double> score, log_ratio;       // knots, both increasing
    double slope = 0.0;                         // beyond the first and the last knot
};

inline ScoreRatio score_ratio(int64_t n, const double* score, const uint8_t* is_target, const double* log_odds, double m, bool single) {
    constexpr double kLimit = 40.0;             // log ratios beyond are certainty in double precision
    ScoreRatio out;
    if (n < 2) return out;
    std::vector<int64_t> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return score[a] != score[b] ? score[a] < score[b] : a < b; });
    // Clamp prior log odds to [-kLimit, +kLimit] so B <= 641 unconditionally and exp() never overflows.
    double low = kLimit, high = -kLimit;
    for (int64_t i = 0; i < n; ++i) {
        const double lo = std::clamp(log_odds[i], -kLimit, kLimit);
        low = std::min(low, lo);
        high = std::max(high, lo);
    }
    const size_t B = static_cast<size_t>(std::floor((high - low) * 8.0)) + 1;
    const auto step = [&](int64_t i) {
        const double lo = std::clamp(log_odds[i], -kLimit, kLimit);
        return std::min(B - 1, static_cast<size_t>((lo - low) * 8.0));
    };
    std::vector<double> share(B, 0.0), rest(B, 0.0);        // p and 1 (DDA), or p and 1 - p (DIA), at the mean of every step
    for (const int64_t i : order) {
        const size_t j = step(i);
        share[j] += std::clamp(log_odds[i], -kLimit, kLimit);
        rest[j] += 1.0;
    }
    for (size_t b = 0; b < B; ++b) {
        const double at = rest[b] > 0.0 ? share[b] / rest[b] : 0.0;
        const double p = 1.0 / (1.0 + std::exp(-at));
        const double q = 1.0 / (1.0 + std::exp(at));
        share[b] = p;
        rest[b] = single ? q : 1.0;
    }
    struct Bin { size_t at; double target, all; };          // rows of a block that share a step of the prior
    struct Block { double rows = 0.0, sum = 0.0, value = 0.0; std::vector<Bin> bin; };
    const auto log_add = [](double r, double s, double g) -> double {
        // Stable log(r + s * exp(g)) for r >= 0, s > 0
        const double ls = std::log(std::max(1e-300, s)) + g;
        if (!(r > 0.0)) return ls;
        const double lr = std::log(r);
        return lr >= ls ? (lr + std::log1p(std::exp(ls - lr))) : (ls + std::log1p(std::exp(lr - ls)));
    };
    const auto log_like = [&](const Block& k, double more, double g) -> double {
        const double grown = 1.0 + more / k.rows;
        double val = 0.0;
        for (const Bin& b : k.bin) val += b.target * log_add(rest[b.at], share[b.at], g) - (b.all * grown) * log_add(m + rest[b.at], share[b.at], g);
        return val;
    };
    // The two logarithms of every step of the prior at log ratios `kStep` apart, for the scan below.
    constexpr double kStep = 2.0;
    constexpr size_t kScan = static_cast<size_t>(2.0 * kLimit / kStep) + 1;
    std::vector<double> scan(B * kScan * 2);
    for (size_t j = 0; j < B; ++j)
        for (size_t c = 0; c < kScan; ++c) {
            const double g = -kLimit + kStep * static_cast<double>(c);
            scan[(j * kScan + c) * 2] = log_add(rest[j], share[j], g);
            scan[(j * kScan + c) * 2 + 1] = log_add(m + rest[j], share[j], g);
        }
    // Slope and curvature of the log likelihood of a block with `more` decoys added, in the log ratio.
    const auto derivative = [&](const Block& k, double more, double g, double& h) {
        const double L = std::exp(g), grown = 1.0 + more / k.rows;
        double d = 0.0;
        h = 0.0;
        for (const Bin& b : k.bin) {
            const double z = share[b.at] * L, q = rest[b.at] + z, r = m + q, all = b.all * grown;
            const double pq = z / q, pr = z / r;
            d += b.target * pq - all * pr;
            h += b.target * pq * (1.0 - pq) - all * pr * (1.0 - pr);
        }
        return d;
    };
    const auto best = [&](const Block& k, double more, double guess) {
        // Coarse global log-likelihood scan over [-kLimit, +kLimit] handles bimodal mixed-prior blocks cleanly.
        double g_best = std::clamp(guess, -kLimit, kLimit);
        double ll_best = log_like(k, more, g_best);
        const double grown = 1.0 + more / k.rows;
        std::array<double, kScan> val{};
        for (const Bin& b : k.bin) {
            const double* const at = scan.data() + b.at * kScan * 2;
            const double all = b.all * grown;
            for (size_t c = 0; c < kScan; ++c) val[c] += b.target * at[2 * c] - all * at[2 * c + 1];
        }
        for (size_t c = 0; c < kScan; ++c) if (val[c] > ll_best) { ll_best = val[c]; g_best = -kLimit + kStep * static_cast<double>(c); }
        double a = std::max(-kLimit, g_best - kStep);
        double b = std::min(kLimit, g_best + kStep);
        double h = 0.0;
        const double da = derivative(k, more, a, h);
        const double db = derivative(k, more, b, h);
        if (da <= 0.0 && db <= 0.0) return a;
        if (da >= 0.0 && db >= 0.0) return b;
        double g = std::clamp(g_best, a + 1e-9, b - 1e-9);
        for (int iter = 0; iter < 200 && b - a > 1e-12; ++iter) {
            const double d = derivative(k, more, g, h);
            if (d > 0.0) a = g; else b = g;
            double next = h < 0.0 ? g - d / h : a - 1.0;
            if (!(next > a && next < b)) next = 0.5 * (a + b);
            if (std::abs(next - g) < 1e-12) break;
            g = next;
        }
        return g;
    };
    std::vector<Block> stack;
    std::vector<Bin> both;
    const int64_t least = std::max<int64_t>(16, n / 65536);     // rows of a block to start with: a matter of time only
    for (int64_t i = 0; i < n;) {
        Block k;
        int64_t e = i;
        while (e < n && (e - i < least || score[order[static_cast<size_t>(e)]] == score[order[static_cast<size_t>(e - 1)]])) ++e;
        if (n - e < least) e = n;       // so few rows at the top would be a block of their own only by accident
        for (; i < e; ++i) {
            const int64_t r = order[static_cast<size_t>(i)];
            k.bin.push_back({step(r), is_target[r] != 0 ? 1.0 : 0.0, 1.0});
            k.rows += 1.0; k.sum += score[r];
        }
        std::sort(k.bin.begin(), k.bin.end(), [](const Bin& a, const Bin& b) { return a.at < b.at; });
        size_t used = 0;
        for (size_t j = 1; j < k.bin.size(); ++j) {
            if (k.bin[j].at == k.bin[used].at) { k.bin[used].target += k.bin[j].target; k.bin[used].all += k.bin[j].all; }
            else k.bin[++used] = k.bin[j];
        }
        k.bin.resize(used + 1);
        k.value = best(k, 0.0, 0.0);
        while (!stack.empty() && stack.back().value >= k.value - 1e-9) {
            const Block& o = stack.back();
            const double guess = (o.value * o.rows + k.value * k.rows) / (o.rows + k.rows);
            both.clear();
            for (auto a = o.bin.cbegin(), b = k.bin.cbegin(); a != o.bin.cend() || b != k.bin.cend();) {
                if (b == k.bin.cend() || (a != o.bin.cend() && a->at < b->at)) both.push_back(*a++);
                else if (a == o.bin.cend() || b->at < a->at) both.push_back(*b++);
                else { both.push_back({a->at, a->target + b->target, a->all + b->all}); ++a; ++b; }
            }
            k.bin.swap(both);
            k.rows += o.rows; k.sum += o.sum;
            stack.pop_back();
            k.value = best(k, 0.0, guess);
        }
        stack.push_back(std::move(k));
    }
    Block below;
    bool has_below = false;
    for (const Block& k : stack) {
        const double at = k.sum / k.rows, value = best(k, 0.5, k.value), L = std::exp(value);
        double true_ones = 0.0;
        for (const Bin& b : k.bin) true_ones += b.target * share[b.at] * L / (rest[b.at] + share[b.at] * L);
        if (true_ones < 0.5) {
            if (out.score.empty()) {
                if (!has_below) {
                    below = k;
                    has_below = true;
                } else {
                    both.clear();
                    for (auto a = below.bin.cbegin(), b = k.bin.cbegin(); a != below.bin.cend() || b != k.bin.cend();) {
                        if (b == k.bin.cend() || (a != below.bin.cend() && a->at < b->at)) both.push_back(*a++);
                        else if (a == below.bin.cend() || b->at < a->at) both.push_back(*b++);
                        else { both.push_back({a->at, a->target + b->target, a->all + b->all}); ++a; ++b; }
                    }
                    below.bin.swap(both);
                    below.rows += k.rows;
                    below.sum += k.sum;
                }
            }
            continue;
        }
        if (!out.score.empty() && !(at > out.score.back())) continue;
        out.score.push_back(at);
        out.log_ratio.push_back(out.log_ratio.empty() ? value : std::max(value, out.log_ratio.back()));
    }
    // Compute upward right-tail slope strictly from the real signal knots (0.0 for a single signal knot, never using the
    // decoy-bulk anchor), then anchor the left tail with the pooled below-signal block whenever no negative knot survived.
    if (out.score.size() >= 2) {
        const double span = out.score.back() - out.score.front();
        if (span > 1e-6 * std::max(1.0, std::abs(out.score.front()))) {
            out.slope = (out.log_ratio.back() - out.log_ratio.front()) / span;
        }
    }
    if (!out.score.empty() && out.log_ratio.front() >= 0.0 && has_below && below.rows > 0.0) {
        const double b_at = below.sum / below.rows;
        const double b_val = std::max(-std::log(1.0 + m * below.rows), best(below, 0.5, 0.0));
        if (b_at < out.score.front() && b_val < out.log_ratio.front()) {
            out.score.insert(out.score.begin(), b_at);
            out.log_ratio.insert(out.log_ratio.begin(), b_val);
        }
    }
    return out;
}

} // namespace cupella

#pragma once
// Which rows are right, learned from which rows are targets.
//
// A target is right or chance, a decoy is chance, and chance falls on a target and on each of its decoys alike. So a row whose log odds to be right against chance are s is
// a target at odds of (1 + e^s) : m, where m is the number of decoys of every target. A model of s can learn from the labels of all rows by their likelihood; no row has to be
// known to be right, and none has to be sure before anything can be learned.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cupella {

class TargetLaw {
public:
    explicit TargetLaw(double decoys) noexcept : share_(decoys / (1.0 + decoys)), log_all_(std::log1p(decoys)) {}
    // How much likelier the label is than if the row were certainly chance, as a logarithm.
    double gain(double s, bool target) const noexcept { return (target ? softplus(s) : 0.0) - softplus(s - log_all_); }
    // Its slope, and the information that a label holds about s.
    void slope(double s, bool target, double& g, double& h) const noexcept {
        const double right = logistic(s), above = logistic(s - log_all_);
        g = target ? right - above : -above;
        h = share_ * right * above * (1.0 - above);
    }
private:
    static double logistic(double s) noexcept { const double e = std::exp(-std::abs(s)); return s >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e); }
    static double softplus(double s) noexcept { return std::log1p(std::exp(-std::abs(s))) + std::max(s, 0.0); }
    double share_, log_all_;
};

// Log odds as a straight line of one score, and how much likelier the labels are with them than if no target were right. One more decoy is counted than there is, as good as the
// best row: what has not been seen among n decoys may still be seen with the next, so the odds stay finite where no decoy comes near the targets.
struct LineLaw {
    double slope = 0.0, at_zero = -std::numeric_limits<double>::infinity(), gain = 0.0;
    double middle = 0.0, scale = 1.0, q99 = 1e30;
    static double phi(double u, double cap) noexcept {
        if (u > cap) return cap + std::log1p(u - cap);
        if (u < -cap) return -cap - std::log1p(-u - cap);
        return u;
    }
    double coord(double score) const noexcept { return phi((score - middle) / scale, q99); }
    double operator()(double score) const noexcept { return slope * coord(score) + at_zero; }
};

inline LineLaw line_law(const std::vector<double>& score, const std::vector<uint8_t>& target, double decoys, [[maybe_unused]] int n_threads) {
    LineLaw out;
    std::vector<double> fscore;
    std::vector<uint8_t> ftgt;
    fscore.reserve(score.size()); ftgt.reserve(score.size());
    std::vector<double> chance;
    for (size_t i = 0; i < score.size(); ++i) {
        if (!std::isfinite(score[i]) || std::abs(score[i]) > 1e30) continue;
        fscore.push_back(score[i]); ftgt.push_back(target[i]);
        if (!target[i]) chance.push_back(score[i]);
    }
    const int64_t n = static_cast<int64_t>(fscore.size());
    if (chance.size() < 2 || chance.size() == fscore.size()) return out;
    std::sort(chance.begin(), chance.end());
    const double middle = chance[chance.size() / 2];
    std::vector<double> away(chance.size());
    std::transform(chance.begin(), chance.end(), away.begin(), [&](double s) { return std::abs(s - middle); });
    std::nth_element(away.begin(), away.begin() + static_cast<std::ptrdiff_t>(away.size() / 2), away.end());
    const double scale = std::max(1e-12, away[away.size() / 2]);
    std::vector<double> all(fscore);
    std::sort(all.begin(), all.end());
    const size_t idx99 = std::min(all.size() - 1, (all.size() * 99) / 100);
    const double q99 = std::max(4.0, (all[idx99] - middle) / scale);
    const auto xof = [&](double sc) noexcept { return LineLaw::phi((sc - middle) / scale, q99); };
    const double top = xof(all.back());
    const TargetLaw law(decoys);
    struct Sums { double gain = 0.0, ga = 0.0, gb = 0.0, haa = 0.0, hab = 0.0, hbb = 0.0; };
    const auto add = [&](Sums& s, double x, bool is_target, double a, double b) {
        double g = 0.0, h = 0.0;
        law.slope(a * x + b, is_target, g, h);
        s.gain += law.gain(a * x + b, is_target);
        s.ga += g * x; s.gb += g; s.haa += h * x * x; s.hab += h * x; s.hbb += h;
    };
    const auto look = [&](double a, double b) {
        std::array<Sums, 64> part{};
#ifdef _OPENMP
        #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(static)
#endif
        for (int64_t k = 0; k < 64; ++k) {
            Sums s;
            for (int64_t i = n * k / 64; i < n * (k + 1) / 64; ++i) add(s, xof(fscore[static_cast<size_t>(i)]), ftgt[static_cast<size_t>(i)] != 0, a, b);
            part[static_cast<size_t>(k)] = s;
        }
        Sums all;
        add(all, top, false, a, b);
        for (const Sums& s : part) { all.gain += s.gain; all.ga += s.ga; all.gb += s.gb; all.haa += s.haa; all.hab += s.hab; all.hbb += s.hbb; }
        return all;
    };
    // To start from: the odds rise as fast as the best decoys become rare, and are even where the labels like it most.
    const size_t few = std::min(chance.size() - 1, static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(chance.size())))));
    double over = 0.0;
    const double x_cut = xof(chance[chance.size() - 1 - few]);
    for (size_t i = chance.size() - few; i < chance.size(); ++i) over += std::max(0.0, xof(chance[i]) - x_cut);
    double a = static_cast<double>(few) / std::max(1e-9, over), b = 0.0;
    Sums now;
    for (int64_t above = 1; above < n; above *= 2) {
        const double even = -a * xof(all[static_cast<size_t>(n - above)]);
        const Sums s = look(a, even);
        if (s.gain > now.gain) { now = s; b = even; }
    }
    if (!(now.gain > 0.0)) return out;
    for (int turn = 0; turn < 100; ++turn) {
        const double haa = now.haa + 1e-9, hbb = now.hbb + 1e-9, det = haa * hbb - now.hab * now.hab;
        if (!(det > 0.0)) break;
        double da = (hbb * now.ga - now.hab * now.gb) / det, db = (haa * now.gb - now.hab * now.ga) / det;
        Sums next = look(a + da, b + db);
        for (int half = 0; half < 10 && !(next.gain >= now.gain); ++half) { da *= 0.5; db *= 0.5; next = look(a + da, b + db); }
        if (!(next.gain >= now.gain)) break;
        a += da;
        b += db;
        const bool done = next.gain - now.gain < 1e-3;
        now = next;
        if (done) break;
    }
    return {a, b, now.gain, middle, scale, q99};
}

// Log odds that a row is right: the line of its first score, corrected by a weighted sum of its columns.
//
// The corrections are held back by a normal prior around zero. Its width follows from the corrections themselves (type II likelihood): their mean square is what is left of the prior
// where the data determine them, so precision = parameters that the data determine / sum of squared weights. Where the columns say nothing beyond the first score, they fade away.
class TargetJudge {
public:
    double gain_of_first = 0.0, gain = 0.0, precision = 0.0, determined = 0.0;      // `determined`: number of weights that the labels determine
    int turns = 0;
    bool converged = false;

    // `x`: rows x columns, of which `row` and `target` name those to learn from; `first`: their first score.
    TargetJudge(const float* x, int64_t columns, const double* first, const int32_t* row, const uint8_t* target, int64_t n, double decoys, int n_threads)
        : d_(static_cast<size_t>(columns)), mean_(d_, 0.0), unit_(d_, 0.0), weight_(d_ + 1, 0.0) {
        std::vector<int32_t> frow;
        std::vector<double> score;
        std::vector<uint8_t> label;
        frow.reserve(static_cast<size_t>(n)); score.reserve(static_cast<size_t>(n)); label.reserve(static_cast<size_t>(n));
        for (int64_t k = 0; k < n; ++k) {
            const double fv = first[row[k]];
            if (!std::isfinite(fv) || std::abs(fv) > 1e30) continue;
            frow.push_back(row[k]); score.push_back(fv); label.push_back(target[row[k]]);
        }
        line_ = line_law(score, label, decoys, n_threads);
        gain = gain_of_first = line_.gain;
        if (!(line_.gain > 0.0)) return;
        const int64_t nf = static_cast<int64_t>(frow.size());
        standardize(x, frow.data(), nf, n_threads);
        learn(x, frow.data(), score, label, decoys, n_threads);
    }

    size_t columns() const noexcept { return d_; }
    void score(const float* x, const double* first, const int32_t* row, int64_t n, double* out, [[maybe_unused]] int n_threads) const {
#ifdef _OPENMP
        #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(static)
#endif
        for (int64_t k = 0; k < n; ++k) {
            const double fv = first[row[k]];
            if (!std::isfinite(fv)) { out[k] = -std::numeric_limits<double>::infinity(); continue; }
            const double fvc = std::clamp(fv, -1e30, 1e30);
            const float* const v = x + static_cast<int64_t>(row[k]) * static_cast<int64_t>(d_);
            double s = (use_line_ ? line_(fvc) : 0.0) + weight_[d_];
            for (size_t j = 0; j < d_; ++j) s += weight_[j] * unit(v[j], j);
            out[k] = s;
        }
    }

private:
    static constexpr int64_t kParts = 64;               // sums over so many parts of the rows do not depend on the number of threads
    static constexpr int64_t kTogether = 32;            // rows
    size_t d_;
    LineLaw line_;
    bool use_line_ = true;
    std::vector<double> mean_, unit_, weight_;          // the last weight is the constant

    double unit(float v, size_t j) const noexcept { return std::isfinite(v) ? std::clamp((static_cast<double>(v) - mean_[j]) * unit_[j], -10.0, 10.0) : 0.0; }

    template <class Sums, class Add> static Sums over_rows(int64_t n, const Sums& zero, [[maybe_unused]] int n_threads, const Add& add) {
        std::vector<Sums> part(static_cast<size_t>(kParts), zero);
#ifdef _OPENMP
        #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(static)
#endif
        for (int64_t p = 0; p < kParts; ++p) add(part[static_cast<size_t>(p)], n * p / kParts, n * (p + 1) / kParts);
        Sums all = zero;
        for (const Sums& s : part) for (size_t i = 0; i < all.size(); ++i) all[i] += s[i];
        return all;
    }

    void standardize(const float* x, const int32_t* row, int64_t n, int n_threads) {
        // Sums of 1, v and v^2 for every column; a second pass around the mean keeps the digits.
        for (int pass = 0; pass < 2; ++pass) {
            const auto s = over_rows(n, std::vector<double>(3 * d_, 0.0), n_threads, [&](std::vector<double>& t, int64_t a, int64_t b) {
                for (int64_t k = a; k < b; ++k) {
                    const float* const v = x + static_cast<int64_t>(row[k]) * static_cast<int64_t>(d_);
                    for (size_t j = 0; j < d_; ++j) if (std::isfinite(v[j])) { const double c = static_cast<double>(v[j]) - mean_[j]; t[3 * j] += 1.0; t[3 * j + 1] += c; t[3 * j + 2] += c * c; }
                }
            });
            for (size_t j = 0; j < d_; ++j) {
                const double m = s[3 * j], off = m > 0.0 ? s[3 * j + 1] / m : 0.0, sd = m > 0.0 ? std::sqrt(std::max(0.0, s[3 * j + 2] / m - off * off)) : 0.0;
                mean_[j] += off;
                unit_[j] = sd > 1e-8 * (1.0 + std::abs(mean_[j])) ? 1.0 / sd : 0.0;
            }
        }
    }

    void learn(const float* x, const int32_t* row, const std::vector<double>& first, const std::vector<uint8_t>& label, double decoys, int n_threads) {
        const int64_t n = static_cast<int64_t>(first.size());
        std::vector<size_t> column;
        for (size_t j = 0; j < d_; ++j) if (unit_[j] != 0.0) column.push_back(j);
        const size_t c = column.size(), p = c + 1, half = p * (p + 1) / 2;
        if (c == 0) { converged = true; return; }
        const TargetLaw law(decoys);
        const auto load = [&](int64_t k, double* z) {
            const float* const v = x + static_cast<int64_t>(row[k]) * static_cast<int64_t>(d_);
            for (size_t j = 0; j < c; ++j) z[j] = unit(v[column[j]], column[j]);
            z[c] = 1.0;
        };
        const auto squares = [&](const std::vector<double>& u) { double q = 0.0; for (size_t j = 0; j < c; ++j) q += u[j] * u[j]; return q; };

        struct FitOut {
            bool use_line = true;
            std::vector<double> w;
            double gain = 0.0, precision = 0.0, determined = 0.0;
            int turns = 0;
            bool converged = false;
        };

        auto run_irls = [&](bool use_line) -> FitOut {
            FitOut res;
            res.use_line = use_line;
            res.w.assign(p, 0.0);
            std::vector<double> s(static_cast<size_t>(n), 0.0), next(static_cast<size_t>(n), 0.0);
            if (use_line) for (size_t k = 0; k < s.size(); ++k) s[k] = line_(first[k]);

            const auto look = [&] {
                return over_rows(n, std::vector<double>(p + half, 0.0), n_threads, [&](std::vector<double>& t, int64_t a, int64_t b) {
                    std::vector<double> z(static_cast<size_t>(kTogether) * p), hz(static_cast<size_t>(kTogether) * p);
                    for (int64_t k0 = a; k0 < b;) {
                        size_t m = 0;
                        for (; k0 < b && m < static_cast<size_t>(kTogether); ++k0) {
                            double g = 0.0, h = 0.0;
                            law.slope(s[static_cast<size_t>(k0)], label[static_cast<size_t>(k0)] != 0, g, h);
                            if (std::abs(g) < 1e-12) continue;
                            double* const r = z.data() + m * p;
                            load(k0, r);
                            for (size_t j = 0; j < p; ++j) { t[j] += g * r[j]; hz[m * p + j] = h * r[j]; }
                            ++m;
                        }
                        double* q = t.data() + p;
                        for (size_t i = 0; i < p; ++i) {
                            for (size_t r = 0; r < m; ++r) { const double f = hz[r * p + i]; const double* const v = z.data() + r * p; for (size_t j = 0; j <= i; ++j) q[j] += f * v[j]; }
                            q += i + 1;
                        }
                    }
                });
            };
            const auto judge = [&](const std::vector<double>& u) {
                return over_rows(n, std::array<double, 1>{0.0}, n_threads, [&](std::array<double, 1>& t, int64_t a, int64_t b) {
                    std::vector<double> z(p);
                    for (int64_t k = a; k < b; ++k) {
                        load(k, z.data());
                        double v = use_line ? line_(first[static_cast<size_t>(k)]) : 0.0;
                        for (size_t j = 0; j < p; ++j) v += u[j] * z[j];
                        next[static_cast<size_t>(k)] = v;
                        t[0] += law.gain(v, label[static_cast<size_t>(k)] != 0);
                    }
                })[0];
            };

            std::vector<double> l(p * p), u(p), step(p);
            double prec = static_cast<double>(c);
            double value = judge(res.w);
            double det_eff = 0.0;
            bool conv = false;
            int trn = 1;
            for (; trn <= 100; ++trn) {
                const std::vector<double> t = look();
                for (size_t i = 0, q = p; i < p; ++i) for (size_t j = 0; j <= i; ++j, ++q) l[i * p + j] = t[q] + (i == j ? (i < c ? prec : 1e-9) : 0.0);
                for (size_t j = 0; j < p; ++j) {
                    for (size_t i = j; i < p; ++i) {
                        double v = l[i * p + j];
                        for (size_t k = 0; k < j; ++k) v -= l[i * p + k] * l[j * p + k];
                        l[i * p + j] = i == j ? std::sqrt(std::max(1e-300, v)) : v / l[j * p + j];
                    }
                }
                for (size_t i = 0; i < p; ++i) { double v = t[i] - (i < c ? prec * res.w[i] : 0.0); for (size_t k = 0; k < i; ++k) v -= l[i * p + k] * step[k]; step[i] = v / l[i * p + i]; }
                for (size_t i = p; i-- > 0;) { double v = step[i]; for (size_t k = i + 1; k < p; ++k) v -= l[k * p + i] * step[k]; step[i] = v / l[i * p + i]; }
                double open = 0.0;
                for (size_t e = 0; e < c; ++e) {
                    std::fill(u.begin(), u.end(), 0.0);
                    for (size_t i = e; i < p; ++i) { double v = i == e ? 1.0 : 0.0; for (size_t k = e; k < i; ++k) v -= l[i * p + k] * u[k]; u[i] = v / l[i * p + i]; open += u[i] * u[i]; }
                }
                det_eff = std::max(0.0, static_cast<double>(c) - prec * open);
                const double before = value - 0.5 * prec * squares(res.w);
                double share = 1.0, after = 0.0, found = 0.0;
                for (int cut = 0; cut < 12; ++cut, share *= 0.5) {
                    for (size_t j = 0; j < p; ++j) u[j] = res.w[j] + share * step[j];
                    found = judge(u);
                    after = found - 0.5 * prec * squares(u);
                    if (after >= before) break;
                }
                if (!(after >= before)) { conv = true; break; }
                res.w = u;
                s.swap(next);
                const bool same = std::abs(found - value) < 1e-2;
                value = found;
                const double wider = det_eff / std::max(1e-12, squares(res.w));
                conv = same && std::abs(std::log(wider / prec)) < 0.05;
                if (conv || !(det_eff > 1e-3)) { conv = true; break; }
                prec = wider;
            }
            res.gain = value;
            res.precision = prec;
            res.determined = det_eff;
            res.turns = trn;
            res.converged = conv;
            return res;
        };

        // Run both (A) residual around 1D line_law and (B) free-intercept linear TargetLaw from s = 0
        // (where every subpopulation retains O(1) gradient, eliminating heteroscedastic Pop-B wipeout!).
        // Pick whichever achieves strictly higher exact TargetLaw log-likelihood (0 trees, 0 extra RAM!).
        FitOut fit_a = run_irls(true);
        FitOut fit_b = run_irls(false);
        const FitOut& best = (fit_b.gain > fit_a.gain + 1e-3) ? fit_b : fit_a;
        use_line_ = best.use_line;
        gain = best.gain;
        precision = best.precision;
        determined = best.determined;
        turns = best.turns;
        converged = best.converged;
        for (size_t j = 0; j < c; ++j) weight_[column[j]] = best.w[j];
        weight_[d_] = best.w[c];
    }
};

} // namespace cupella

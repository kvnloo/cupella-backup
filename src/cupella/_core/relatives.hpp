#pragma once
// Near relatives of a match: the peptides that differ from it in one or two residues and that the precursor mass admits as well.
//
// The protein of another species, or a variant that the database lacks, leaves a spectrum in which most fragments are those of the sequence in the database. No decoy
// resembles the true peptide as much, so the competition with decoys does not see such an error. The spectrum does: where the two sequences differ, the fragments of
// the relative are there and those of the match are not. An exchange of residue i moves the b ions behind it and the y ions before it, a second one at j moves them
// back. So the fragments of any relative are those of the match, on a stretch of bonds moved by one of a few hundred mass differences, and sums along the sequence give
// the likelihood ratio of all of them (about a thousand) to the match.
//
// Isotopes, usual losses and other peptides in the spectrum may lie where a relative has its fragments. How often they do is told by relatives that do not exist: those of
// ANOTHER peptide of the same length. They move fragments by the same masses, back and forth over as many bonds; only the residues are wrong.
//
// Asparagine and glutamine that have lost their amide in the tube look like aspartate and glutamate. Such a match is right, so these two exchanges are summed by themselves.
#include "site_model.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cupella {
namespace relatives {

constexpr double kNone = -std::numeric_limits<double>::infinity();
constexpr double kCarbonMonoxide = 27.99491462;         // what a b ion loses to become an a ion

struct PrecursorErrors {                                // of right matches, in ppm; `chance`: share of others within the tolerance
    double shift = 0.0, spread = 1.0, chance = 0.01, tol = 20.0;
    std::array<double, 4> isotope_log_prior{};          // for errors of -1 to 2 isotopes
    double log_density(double error) const noexcept {
        const double z = (error - shift) / spread;
        return std::log((1.0 - chance) * std::exp(-0.5 * z * z) / (spread * 2.5066282746310002) + chance / (2.0 * tol));
    }
};

// What evolution puts in the place of a residue, and how often: from the scores of BLOSUM62 (half bits) and the frequencies of the residues. I and L weigh the same, so they are
// one residue here: nothing exchanges them, and what becomes one of them counts for both.
class Exchanges {
public:
    struct One { double moved, share; bool acid; };                     // `acid`: an amide that becomes an acid
    struct Two { double moved, first, second, share; bool acid; };

    Exchanges(const ResidueMasses& masses, double near = 0.0) : near_(near) {
        static constexpr const char* kOrder = "ARNDCQEGHILKMFPSTWYV";
        static constexpr int kScore[20][20] = {
            {4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0}, {-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3},
            {-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3}, {-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3},
            {0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1}, {-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2},
            {-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2}, {0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3},
            {-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3}, {-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3},
            {-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1}, {-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2},
            {-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1}, {-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1},
            {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2}, {1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2},
            {0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0}, {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3},
            {-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1}, {0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4}};
        static constexpr double kFrequency[20] = {0.0781, 0.0513, 0.0449, 0.0536, 0.0193, 0.0426, 0.0630, 0.0738, 0.0220, 0.0514, 0.0902, 0.0574, 0.0224, 0.0386, 0.0520, 0.0712, 0.0584, 0.0133, 0.0322, 0.0644};
        for (auto& v : one_admitted_) v.assign(1, 0.0);
        for (auto& v : two_admitted_) v.assign(1, 0.0);
        const auto mass = [&](char c) { return masses.aa[static_cast<size_t>(c)]; };
        for (int a = 0; a < 20; ++a) {
            std::vector<One>& row = one_[at(kOrder[a])];
            double sum = 0.0;
            for (int b = 0; b < 20; ++b) {
                const char from = kOrder[a], to = kOrder[b];
                if (to == 'I' || same(from, to)) continue;
                double often = kFrequency[b] * std::exp2(0.5 * kScore[a][b]);
                if (to == 'L') often += kFrequency[9] * std::exp2(0.5 * kScore[a][9]);
                row.push_back({mass(to) - mass(from), often, (from == 'N' && to == 'D') || (from == 'Q' && to == 'E')});
                sum += often;
            }
            for (One& x : row) x.share /= sum;
            std::stable_sort(row.begin(), row.end(), [](const One& u, const One& v) { return u.moved < v.moved; });
            std::vector<double>& adm1 = one_admitted_[at(kOrder[a])];
            adm1.resize(row.size() + 1, 0.0);
            for (size_t k = 0; k < row.size(); ++k) {
                adm1[k + 1] = adm1[k] + ((!row[k].acid && std::abs(row[k].moved) >= 1e-6) ? row[k].share : 0.0);
            }
        }
        for (int a = 0; a < 20; ++a) for (int b = 0; b < 20; ++b) {
            const size_t idx = at(kOrder[a]) * 27 + at(kOrder[b]);
            std::vector<Two>& row = two_[idx];
            for (const One& x : one_[at(kOrder[a])]) for (const One& y : one_[at(kOrder[b])]) {
                const double moved = x.moved + y.moved, turns = std::round(moved / MASS_C13_DIFF);
                if (std::abs(turns) <= 3.0 && std::abs(moved - turns * MASS_C13_DIFF) <= near_) row.push_back({moved, x.moved, y.moved, x.share * y.share, x.acid && y.acid});
            }
            std::stable_sort(row.begin(), row.end(), [](const Two& u, const Two& v) { return u.moved < v.moved; });
            std::vector<double>& adm = two_admitted_[idx];
            adm.resize(row.size() + 1, 0.0);
            for (size_t k = 0; k < row.size(); ++k) {
                adm[k + 1] = adm[k] + ((!row[k].acid && std::abs(row[k].second) >= 1e-6) ? row[k].share : 0.0);
            }
        }
    }
    static bool same(char a, char b) noexcept { return a == b || ((a == 'I' || a == 'L') && (b == 'I' || b == 'L')); }
    const std::vector<One>& of(char residue) const noexcept { return one_[at(residue)]; }
    const std::vector<double>& admitted_one_prefix(char residue) const noexcept { return one_admitted_[at(residue)]; }
    const std::vector<Two>& of(char a, char b) const noexcept { return two_[at(a) * 27 + at(b)]; }
    const std::vector<double>& admitted_prefix(char a, char b) const noexcept { return two_admitted_[at(a) * 27 + at(b)]; }
    double near() const noexcept { return near_; }

private:
    std::array<std::vector<One>, 27> one_;
    std::array<std::vector<double>, 27> one_admitted_;
    double near_;
    std::array<std::vector<Two>, 27 * 27> two_;
    std::array<std::vector<double>, 27 * 27> two_admitted_;
    static size_t at(char c) noexcept {
        const unsigned u = static_cast<unsigned>(static_cast<unsigned char>(c)) - static_cast<unsigned>('A');
        return u < 26U ? static_cast<size_t>(u) : 26U;
    }
};

// For every match one with another sequence of the same length, -1 without one: the next of a cycle whose order depends on nothing but the sequences.
inline std::vector<int64_t> another_of_this_length(const MatchBatch& b) {
    const auto text = [&](int64_t i) { return std::string_view(b.residues + b.offset[i], static_cast<size_t>(b.offset[i + 1] - b.offset[i])); };
    std::vector<uint64_t> mixed(static_cast<size_t>(b.n));
    std::vector<int64_t> order(static_cast<size_t>(b.n)), out(static_cast<size_t>(b.n), -1);
    const auto norm = [](char c) noexcept -> char { return c == 'I' ? 'L' : c; };
    const auto il_cmp = [&](std::string_view a, std::string_view c) noexcept -> int {
        for (size_t k = 0; k < a.size(); ++k) {
            const char ca = norm(a[k]), cc = norm(c[k]);
            if (ca != cc) return ca < cc ? -1 : 1;
        }
        return 0;
    };
    for (int64_t i = 0; i < b.n; ++i) {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (const char c : text(i)) h = (h ^ static_cast<uint8_t>(norm(c))) * 0x100000001B3ULL;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
        mixed[static_cast<size_t>(i)] = h ^ (h >> 31);
        order[static_cast<size_t>(i)] = i;
    }
    std::sort(order.begin(), order.end(), [&](int64_t x, int64_t y) {
        const auto a = text(x), c = text(y);
        if (a.size() != c.size()) return a.size() < c.size();
        const uint64_t p = mixed[static_cast<size_t>(x)], q = mixed[static_cast<size_t>(y)];
        if (p != q) return p < q;
        const int cmp = il_cmp(a, c);
        if (cmp != 0) return cmp < 0;
        if (a != c) return a < c;
        return x < y;
    });
    for (size_t from = 0; from < order.size();) {
        size_t to = from;
        while (to < order.size() && text(order[to]).size() == text(order[from]).size()) ++to;
        for (size_t k = from; k < to;) {        // I/L-equal sequences stand together: all of them take the first of the next
            size_t next = k;
            while (next < to && il_cmp(text(order[next]), text(order[k])) == 0) ++next;
            const int64_t other = next < to ? order[next] : il_cmp(text(order[from]), text(order[k])) != 0 ? order[from] : -1;
            for (; k < next; ++k) out[static_cast<size_t>(order[k])] = other;
        }
        from = to;
    }
    return out;
}

// Logs of likelihood ratios to the match as it stands, summed over one and over two of its `amides` (N, Q) turned into acids; over all peptides that one and that two exchanges
// make of it, each as often as evolution makes that exchange of these residues; and over those of another peptide. `admitted`: how often evolution makes an exchange, or two,
// that the search takes for the match because the mass agrees at one of the isotopes it allows.
struct Weights {
    int32_t amides = 0;
    std::array<double, 2> acid{kNone, kNone}, relative{kNone, kNone}, other{kNone, kNone}, admitted{0.0, 0.0};
};

struct Fragments { std::vector<double> expected, height, error, chance; std::vector<uint8_t> seen; };

class Weigher {
public:
    Weigher(const ResidueMasses& masses, const Exchanges& exchanges) : masses_(masses), exchanges_(exchanges) {}

    // The fragments of a match as its model expects them, and which peaks they are. False if there is nothing to weigh.
    bool load(const SpectraRun& run, const MatchBatch& b, int64_t i, const std::vector<spectrum_model::Model>& models, const int32_t* fold, const uint8_t* claimed,
              const FragmentTolerance& tol, double lo, double hi) {
        batch_.predict(b, i, i + 1, models, fold, masses_, lo, hi);
        return load_from_batch(run, b, i, batch_, 0, fold, claimed, tol);
    }

    bool load_from_batch(const SpectraRun& run, const MatchBatch& b, int64_t i, const spectrum_model::IonBatch& batch, size_t batch_pos,
                         const int32_t* fold, const uint8_t* claimed, const FragmentTolerance& tol) {
        tol_ = &tol;
        if (!peptide_.load(b, i, masses_)) return false;
        letters_ = b.residues + b.offset[i];
        const auto& e = batch.of_model[static_cast<size_t>(fold[i])];
        const auto& r = batch.range[batch_pos];
        if (r.n == 0) return false;
        const bool same_tol = has_last_tol_ && last_tol_.ppm == tol.ppm && last_tol_.da == tol.da && last_tol_.shift_ppm == tol.shift_ppm && last_tol_.shift_da == tol.shift_da;
        if (last_run_ != &run || last_spec_ != b.spec[i] || last_claimed_ != claimed || !same_tol) {
            peaks_.load(run, b.spec[i], claimed);
            last_run_ = &run; last_spec_ = b.spec[i]; last_claimed_ = claimed; last_tol_ = tol; has_last_tol_ = true;
            if (peaks_.n > 0) prepare_peaks();
        }
        if (peaks_.n == 0) return false;
        double top = kNone, sum = 0.0;
        for (int q = 0; q < r.n; ++q) top = std::max(top, e.f[r.first + static_cast<size_t>(q)]);
        for (int q = 0; q < r.n; ++q) sum += std::exp(e.f[r.first + static_cast<size_t>(q)] - top);
        ion_.clear(); expected_.clear(); peak_.clear();
        taken_.assign(static_cast<size_t>(peaks_.n), 0);
        double total = 0.0;
        for (int q = 0; q < r.n; ++q) {
            const spectrum_model::Ion& ion = e.ion[r.first + static_cast<size_t>(q)];
            if (ion.at < peaks_.mz[0] - 0.5 || ion.at > peaks_.mz[peaks_.n - 1] + 0.5) continue;
            ion_.push_back(ion);
            expected_.push_back(e.f[r.first + static_cast<size_t>(q)] - top - std::log(sum));
            peak_.push_back(strongest(ion.at));
            if (peak_.back() >= 0) total += static_cast<double>(peaks_.intensity[peak_.back()]);
        }
        const double level = total > 0.0 ? std::log(total) - typical_ : 0.0;
        for (double& u : expected_) u += level;
        for (size_t q = 0; q < ion_.size(); ++q) {      // what the match explains, with its isotopes and usual losses, speaks for no relative
            if (peak_[q] < 0) continue;
            taken_[static_cast<size_t>(peak_[q])] = 1;
            for (const double away : {MASS_C13_DIFF, 2.0 * MASS_C13_DIFF, -MASS_H2O, -MASS_NH3, -kCarbonMonoxide})
                if (const int64_t p = strongest(ion_[q].at + away / ion_[q].charge); p >= 0) taken_[static_cast<size_t>(p)] = 1;
        }
        const double hi_peak_mz = peaks_.mz[peaks_.n - 1];
        for (int k = 1; k + 1 < peptide_.length; ++k)   // nor do the fragments from its middle, broken at both ends
            for (int l = k; l + 1 < peptide_.length; ++l) {
                const double at = peptide_.prefix[static_cast<size_t>(l)] - peptide_.prefix[static_cast<size_t>(k) - 1] + MASS_PROTON;
                const double c_lo = tol_->centre(at - kCarbonMonoxide);
                if (c_lo - tol_->half_width(std::abs(c_lo)) > hi_peak_mz) continue;
                for (const double away : {0.0, -kCarbonMonoxide}) if (const int64_t p = strongest(at + away); p >= 0) taken_[static_cast<size_t>(p)] = 1;
            }
        return !ion_.empty();
    }

    void show(Fragments& out) const {
        for (size_t q = 0; q < ion_.size(); ++q) {
            const int64_t p = peak_[q];
            out.expected.push_back(expected_[q]);
            out.seen.push_back(p >= 0 ? 1 : 0);
            out.height.push_back(p >= 0 ? height_[static_cast<size_t>(p)] : 0.0);
            out.error.push_back(p >= 0 ? error(p, ion_[q].at) : 0.0);
            out.chance.push_back(p >= 0 ? chance_[static_cast<size_t>(p)] : 0.0);
        }
    }

    // `mass`: of the precursor as measured, uncharged. `other`: another peptide of the same length, or null.
    Weights weigh(double mass, const site_model::Curves& curves, const PrecursorErrors& errors, const char* other) {
        const int n = peptide_.length;
        own_mass_ = peptide_.total + MASS_H2O + peptide_.moved;
        off_ = mass - own_mass_;
        curves_ = &curves;
        curves_const_ = -std::log(curves.s) - std::log(curves.t) + 0.6931471805599453 - 2.0 * site_model::kHalfLog2Pi;
        inv_cs_ = 1.0 / curves.s;
        inv_ct_ = 1.0 / curves.t;
        errors_ = &errors;
        seen_.resize(ion_.size()); missing_.resize(ion_.size()); own_.resize(ion_.size());
        for (size_t q = 0; q < ion_.size(); ++q) {
            seen_[q] = std::clamp(curves.a0 + curves.a1 * std::max(-700.0, expected_[q]), -35.0, 35.0);
            missing_[q] = -std::log1p(std::exp(seen_[q]));
            own_[q] = odds(q, peak_[q], ion_[q].at);
        }
        reset_known(); sum_.clear();
        here_ = 0.0;
        const double stands = precursor(0.0);
        here_ = stands == kNone ? std::log(errors.chance / (2.0 * errors.tol)) + *std::min_element(errors.isotope_log_prior.begin(), errors.isotope_log_prior.end()) : stands;
        Weights w;
        std::array<double, spectrum_model::kMaxLength> gain{};          // what the modification of a residue adds to its mass, lost with the residue
        for (int k = 0; k < n; ++k) {
            const size_t u = static_cast<size_t>(k);
            gain[u] = (k == 0 ? peptide_.shift[0] : peptide_.shift[u] - peptide_.shift[u - 1]);
            if (letters_[k] == 'N' || letters_[k] == 'Q') ++w.amides;
        }
        std::array<double, 2> acid{0.0, 0.0}, relative{0.0, 0.0}, another{0.0, 0.0};
        sum_over(letters_, gain.data(), relative, &acid, &w.admitted);
        if (other != nullptr) sum_over(other, nullptr, another, nullptr, nullptr);
        for (size_t k = 0; k < 2; ++k) { w.acid[k] = std::log(acid[k]); w.relative[k] = std::log(relative[k]); w.other[k] = std::log(another[k]); }
        return w;
    }

private:
    const ResidueMasses& masses_;
    const Exchanges& exchanges_;
    const FragmentTolerance* tol_ = nullptr;
    const site_model::Curves* curves_ = nullptr;
    const PrecursorErrors* errors_ = nullptr;
    const char* letters_ = nullptr;
    spectrum_model::Peptide peptide_;
    spectrum_model::IonBatch batch_;
    spectrum_model::Peaks peaks_;
    double own_mass_ = 0.0, off_ = 0.0, here_ = 0.0;
    double typical_ = 0.0, spread_ = 1.0, base_ = 0.0, curves_const_ = 0.0, inv_cs_ = 1.0, inv_ct_ = 1.0;
    std::vector<double> height_, chance_;       // of every peak
    std::vector<uint8_t> taken_;                // peaks that the match explains
    std::vector<int32_t> first_of_;             // first peak at or above every whole m/z
    std::vector<spectrum_model::Ion> ion_;
    std::vector<double> expected_, seen_, missing_, own_;
    std::vector<int64_t> peak_;
    const SpectraRun* last_run_ = nullptr;
    int32_t last_spec_ = -1;
    const uint8_t* last_claimed_ = nullptr;
    FragmentTolerance last_tol_{};
    bool has_last_tol_ = false;
    struct KnownSlot { int64_t key = 0; uint32_t val = 0, gen = 0; };
    static constexpr size_t kKnownMask = 1023;
    std::vector<KnownSlot> flat_known_ = std::vector<KnownSlot>(kKnownMask + 1);
    uint32_t known_gen_ = 1;
    bool use_overflow_ = false;
    std::unordered_map<int64_t, size_t> overflow_known_;
    std::vector<double> sum_;

    void reset_known() noexcept {
        ++known_gen_;
        if (known_gen_ == 0) {
            for (auto& s : flat_known_) s.gen = 0;
            known_gen_ = 1;
        }
        if (use_overflow_) { overflow_known_.clear(); use_overflow_ = false; }
    }

    // Sums over all peptides that one and that two exchanges make of `letters`, by how these move the fragments of the match. With letters other than those of the match (`gain` is
    // null) an exchange of residues that both have in the same places is left out, because that peptide does exist; the others stand for it.
    void sum_over(const char* letters, const double* gain, std::array<double, 2>& sum, std::array<double, 2>* acid, std::array<double, 2>* admitted) {
        const int n = peptide_.length;
        const double reach = errors_->tol * 1e-6 * own_mass_;
        const auto agrees = [&](double moved) {         // would a precursor that weighs `moved` more pass for the match?
            const double turns = std::round(moved * (1.0 / MASS_C13_DIFF));
            return turns >= -1.0 && turns <= 2.0 && std::abs(moved - turns * MASS_C13_DIFF) <= reach;
        };
        const auto ratio = [](double log_ratio) { return std::exp(std::min(log_ratio, 700.0)); };
        std::array<double, 2> all{0.0, 0.0}, used{0.0, 0.0};
        const auto shared = [&](int k) { return gain == nullptr && Exchanges::same(letters[k], letters_[k]); };
        const double sh_obs = off_ - errors_->shift * 1e-6 * own_mass_;
        const double k_obs = std::round(sh_obs * (1.0 / MASS_C13_DIFF));
        const bool listed = (std::abs(sh_obs - k_obs * MASS_C13_DIFF) + reach <= exchanges_.near()) && k_obs >= -1.0 && k_obs <= 2.0;
        const bool disjoint_agrees = reach < 0.49 * MASS_C13_DIFF;
        // Build sorted, merged non-overlapping precursor tolerance intervals [lo, hi] covering all iso in {-1, 0, 1, 2}
        const double center_base = off_ - errors_->shift * 1e-6 * own_mass_;
        const double half_tol = errors_->tol * 1e-6 * own_mass_ + 1e-9;
        std::array<std::pair<double, double>, 4> prec_ivs;
        int n_ivs = 0;
        for (int iso = 2; iso >= -1; --iso) {
            const double lo_v = center_base - iso * MASS_C13_DIFF - half_tol;
            const double hi_v = center_base - iso * MASS_C13_DIFF + half_tol;
            if (n_ivs > 0 && lo_v <= prec_ivs[static_cast<size_t>(n_ivs - 1)].second) {
                prec_ivs[static_cast<size_t>(n_ivs - 1)].second = std::max(prec_ivs[static_cast<size_t>(n_ivs - 1)].second, hi_v);
            } else {
                prec_ivs[static_cast<size_t>(n_ivs++)] = {lo_v, hi_v};
            }
        }
        const auto two_prec_only = [&](int i, int j, double first, double second, double share, bool is_acid) {
            const double moved = first + second;
            if (std::abs(second) < 1e-6) return;
            const double value = precursor(moved);
            if (value == kNone || (is_acid && acid == nullptr)) return;
            if (!is_acid) { all[1] += share; if (shared(i) && shared(j)) return; }
            double v = part(0, first, i + 1, j) + part(1, second, i + 1, j) + value;
            if (std::abs(moved) > 1e-6) v += part(0, moved, j + 1, n - 1) + part(1, moved, 1, i);
            if (is_acid) (*acid)[1] += ratio(v); else { used[1] += share; sum[1] += share * ratio(v); }
        };
        const auto one_prec_only = [&](int i, double moved, double share, bool is_acid) {
            const double value = precursor(moved);
            if (value == kNone || (is_acid && acid == nullptr)) return;
            if (!is_acid) { all[0] += share; if (shared(i)) return; }
            const double v = part(0, moved, i + 1, n - 1) + part(1, moved, 1, i) + value;
            if (is_acid) (*acid)[0] += ratio(v); else { used[0] += share; sum[0] += share * ratio(v); }
        };
        for (int i = 0; i < n; ++i) {
            const double a = gain == nullptr ? 0.0 : gain[i];
            const bool plain = std::abs(a) < 1e-6;
            const bool exact_a = (a == 0.0);
            const auto& row1_i = exchanges_.of(letters[i]);
            if (admitted != nullptr && !row1_i.empty()) {
                if (exact_a && disjoint_agrees) {
                    const auto& adm1 = exchanges_.admitted_one_prefix(letters[i]);
                    for (int iso = -1; iso <= 2; ++iso) {
                        const double c_iso = iso * MASS_C13_DIFF;
                        const size_t lo_k = static_cast<size_t>(std::lower_bound(row1_i.begin(), row1_i.end(), c_iso - reach,
                            [](const Exchanges::One& e, double v) { return e.moved < v; }) - row1_i.begin());
                        const size_t hi_k = static_cast<size_t>(std::upper_bound(row1_i.begin() + static_cast<std::ptrdiff_t>(lo_k), row1_i.end(), c_iso + reach,
                            [](double v, const Exchanges::One& e) { return v < e.moved; }) - row1_i.begin());
                        (*admitted)[0] += adm1[hi_k] - adm1[lo_k];
                    }
                } else {
                    for (const auto& x : row1_i) if (std::abs(x.moved - a) >= 1e-6 && !(x.acid && plain) && agrees(x.moved - a)) (*admitted)[0] += x.share;
                }
            }
            for (int iv = 0; iv < n_ivs; ++iv) {
                auto it_lo = std::lower_bound(row1_i.begin(), row1_i.end(), prec_ivs[static_cast<size_t>(iv)].first + a,
                    [](const Exchanges::One& e, double v) { return e.moved < v; });
                auto it_hi = std::upper_bound(it_lo, row1_i.end(), prec_ivs[static_cast<size_t>(iv)].second + a,
                    [](double v, const Exchanges::One& e) { return v < e.moved; });
                for (auto it = it_lo; it != it_hi; ++it) {
                    if (std::abs(it->moved - a) >= 1e-6) one_prec_only(i, it->moved - a, it->share, it->acid && plain);
                }
            }
            for (int j = i + 1; j < n; ++j) {
                const double b = gain == nullptr ? 0.0 : gain[j];
                if (listed && exact_a && b == 0.0) {
                    const auto& row2 = exchanges_.of(letters[i], letters[j]);
                    if (admitted != nullptr && !row2.empty()) {
                        if (disjoint_agrees) {
                            const auto& adm = exchanges_.admitted_prefix(letters[i], letters[j]);
                            for (int iso = -1; iso <= 2; ++iso) {
                                const double c_iso = iso * MASS_C13_DIFF;
                                const size_t lo_k = static_cast<size_t>(std::lower_bound(row2.begin(), row2.end(), c_iso - reach,
                                    [](const Exchanges::Two& e, double v) { return e.moved < v; }) - row2.begin());
                                const size_t hi_k = static_cast<size_t>(std::upper_bound(row2.begin() + static_cast<std::ptrdiff_t>(lo_k), row2.end(), c_iso + reach,
                                    [](double v, const Exchanges::Two& e) { return v < e.moved; }) - row2.begin());
                                (*admitted)[1] += adm[hi_k] - adm[lo_k];
                            }
                        } else {
                            for (const auto& x : row2) if (!x.acid && std::abs(x.second) >= 1e-6 && agrees(x.moved)) (*admitted)[1] += x.share;
                        }
                    }
                    for (int iv = 0; iv < n_ivs; ++iv) {
                        auto it_lo = std::lower_bound(row2.begin(), row2.end(), prec_ivs[static_cast<size_t>(iv)].first,
                            [](const Exchanges::Two& e, double v) { return e.moved < v; });
                        auto it_hi = std::upper_bound(it_lo, row2.end(), prec_ivs[static_cast<size_t>(iv)].second,
                            [](double v, const Exchanges::Two& e) { return v < e.moved; });
                        for (auto it = it_lo; it != it_hi; ++it) two_prec_only(i, j, it->first, it->second, it->share, it->acid);
                    }
                    continue;
                }
                const auto& row1_j = exchanges_.of(letters[j]);
                for (const auto& x : exchanges_.of(letters[i])) {
                    const double dx = x.moved - a;
                    if (std::abs(dx) < 1e-6) continue;
                    if (admitted != nullptr) {
                        for (const auto& y : row1_j) {
                            const double dy = y.moved - b;
                            if (std::abs(dy) >= 1e-6 && !(x.acid && y.acid && plain && std::abs(b) < 1e-6) && agrees(dx + dy)) (*admitted)[1] += x.share * y.share;
                        }
                    }
                    for (int iv = 0; iv < n_ivs; ++iv) {
                        const double need_lo = prec_ivs[static_cast<size_t>(iv)].first - dx + b;
                        const double need_hi = prec_ivs[static_cast<size_t>(iv)].second - dx + b;
                        auto it_lo = std::lower_bound(row1_j.begin(), row1_j.end(), need_lo,
                            [](const Exchanges::One& e, double v) { return e.moved < v; });
                        auto it_hi = std::upper_bound(it_lo, row1_j.end(), need_hi,
                            [](double v, const Exchanges::One& e) { return v < e.moved; });
                        for (auto it = it_lo; it != it_hi; ++it) {
                            two_prec_only(i, j, dx, it->moved - b, x.share * it->share, x.acid && it->acid && plain && std::abs(b) < 1e-6);
                        }
                    }
                }
            }
        }
        for (size_t k = 0; k < 2; ++k) if (used[k] > 0.0) sum[k] *= all[k] / used[k];
    }

    // How much likelier the measured mass is, at the likeliest isotope, if the precursor weighs `moved` more than the match. -infinity where the search does not allow it.
    double precursor(double moved) const noexcept {
        const PrecursorErrors& e = *errors_;
        const double low = off_ - (e.shift + e.tol) * 1e-6 * own_mass_ - 2.0 * MASS_C13_DIFF, width = 2.0 * e.tol * 1e-6 * own_mass_, turns = (moved - low) * (1.0 / MASS_C13_DIFF);
        if (width < MASS_C13_DIFF && (turns < 0.0 || turns >= 4.0 || (turns - std::floor(turns)) * MASS_C13_DIFF > width)) return kNone;
        double best = kNone;
        for (int iso = -1; iso <= 2; ++iso) {
            const double error = 1e6 * (off_ - moved - iso * MASS_C13_DIFF) / own_mass_;
            if (std::abs(error - e.shift) <= e.tol) best = std::max(best, e.isotope_log_prior[static_cast<size_t>(iso + 1)] + e.log_density(error));
        }
        return best - here_;
    }

    void prepare_peaks() {
        const size_t n = static_cast<size_t>(peaks_.n);
        height_.assign(n, 0.0); chance_.assign(n, 0.0);
        double m = 0.0, sum = 0.0, square = 0.0;
        for (size_t p = 0; p < n; ++p) if (peaks_.intensity[p] > 0.0f) { const double lv = std::log(static_cast<double>(peaks_.intensity[p])); height_[p] = lv; m += 1.0; sum += lv; }
        typical_ = m > 0.0 ? sum / m : 0.0;
        for (size_t p = 0; p < n; ++p) if (peaks_.intensity[p] > 0.0f) { const double d = height_[p] - typical_; height_[p] = d; square += d * d; }
        spread_ = std::sqrt((square + 5.0) / (m + 5.0));
        const double inv_spread = 1.0 / spread_, log_spread_term = -std::log(spread_) - site_model::kHalfLog2Pi;
        size_t lo = 0, hi = 0;
        for (size_t p = 0; p < n; ++p) {
            while (peaks_.mz[lo] < peaks_.mz[p] - site_model::kHalfWindow) ++lo;
            while (hi < n && peaks_.mz[hi] <= peaks_.mz[p] + site_model::kHalfWindow) ++hi;
            if (!(peaks_.intensity[p] > 0.0f)) continue;
            const double w = tol_->half_width(peaks_.mz[p]), near = static_cast<double>(hi - lo);
            const double by_chance = std::clamp(-std::expm1(-2.0 * w * (near + 0.5) / (2.0 * site_model::kHalfWindow)), 1e-9, 0.99);
            const double z = height_[p] * inv_spread;
            chance_[p] = std::log(by_chance) - 0.5 * z * z + log_spread_term;
        }
        first_of_.clear();
        bool ok_grid = (n > 0);
        for (size_t p = 0; p < n && ok_grid; ++p) {
            if (!std::isfinite(peaks_.mz[p]) || (p > 0 && peaks_.mz[p] < peaks_.mz[p - 1])) ok_grid = false;
        }
        if (ok_grid) {
            base_ = std::floor(peaks_.mz[0]);
            const double span_mz = peaks_.mz[n - 1] - base_;
            if (std::isfinite(span_mz) && span_mz >= 0.0 && span_mz <= 1e6) {
                const size_t bins = static_cast<size_t>(span_mz * 16.0) + 3;
                first_of_.assign(bins, static_cast<int32_t>(n));
                for (size_t p = n; p-- > 0;) {
                    const size_t idx = static_cast<size_t>((peaks_.mz[p] - base_) * 16.0);
                    if (idx < bins) first_of_[idx] = static_cast<int32_t>(p);
                }
                for (size_t k = bins - 1; k-- > 0;) first_of_[k] = std::min(first_of_[k], first_of_[k + 1]);
            }
        }
    }
    // The strongest peak at a mass, -1 without one. `mine`: of those that the match explains only this one may be it; -2: all may.
    int64_t strongest(double theoretical_mz, int64_t mine = -2) const noexcept {
        if (!std::isfinite(theoretical_mz) || peaks_.n <= 0) return -1;
        const double at = tol_->centre(theoretical_mz), w = tol_->half_width(at), from = at - w;
        if (first_of_.empty()) {
            int64_t best = -1;
            for (int64_t p = 0; p < peaks_.n; ++p) {
                const double mz = peaks_.mz[p];
                if (!std::isfinite(mz) || mz < from || mz > at + w || !(peaks_.intensity[p] > 0.0f) || (mine != -2 && p != mine && taken_[static_cast<size_t>(p)] != 0)) continue;
                if (best < 0 || peaks_.intensity[p] > peaks_.intensity[best]) best = p;
            }
            return best;
        }
        if (at + w < base_) return -1;
        const double k = std::max(0.0, (from - base_) * 16.0);
        if (k >= static_cast<double>(first_of_.size())) return -1;
        int64_t best = -1;
        for (int64_t p = first_of_[static_cast<size_t>(k)]; p < peaks_.n && peaks_.mz[p] <= at + w; ++p) {
            if (peaks_.mz[p] < from || !(peaks_.intensity[p] > 0.0f) || (mine != -2 && p != mine && taken_[static_cast<size_t>(p)] != 0)) continue;
            if (best < 0 || peaks_.intensity[p] > peaks_.intensity[best]) best = p;
        }
        return best;
    }
    double error(int64_t p, double theoretical_mz) const noexcept {
        const double at = tol_->centre(theoretical_mz);
        return (peaks_.mz[p] - at) / tol_->half_width(at);
    }
    // Log likelihood ratio of a fragment that should be at this mass to none being there.
    double odds(size_t q, int64_t p, double theoretical_mz) const noexcept {
        if (p < 0) return missing_[q];
        const site_model::Curves& c = *curves_;
        const double u = std::max(-700.0, expected_[q]), z = (height_[static_cast<size_t>(p)] - c.c0 - c.c1 * u) * inv_cs_, d = error(p, theoretical_mz) * inv_ct_;
        const double fits = seen_[q] + missing_[q] - 0.5 * (z * z + d * d) + curves_const_ - chance_[static_cast<size_t>(p)];
        const double top = std::max(fits, missing_[q]);
        return top + std::log1p(std::exp(std::min(fits, missing_[q]) - top));
    }
    // Log odds that the b (type 0) or y ions (type 1) of the bonds from `first` to `last` gain when they are looked for `moved` Da higher.
    double part(int type, double moved, int first, int last) {
        if (first > last || !std::isfinite(moved) || std::abs(moved) > 1e6) return 0.0;
        const size_t n = static_cast<size_t>(peptide_.length);
        const int64_t key = std::llround(moved * 1e5) * 2 + type;
        size_t off_val = 0;
        bool fresh = false;
        size_t idx = (static_cast<uint64_t>(key) * 0x9E3779B97F4A7C15ULL >> 54) & kKnownMask;
        size_t probes = 0;
        for (; probes < 64; ++probes, idx = (idx + 1) & kKnownMask) {
            KnownSlot& sl = flat_known_[idx];
            if (sl.gen != known_gen_) {
                off_val = sum_.size();
                sl = {key, static_cast<uint32_t>(off_val), known_gen_};
                fresh = true;
                break;
            }
            if (sl.key == key) { off_val = sl.val; break; }
        }
        if (probes == 64) {
            use_overflow_ = true;
            auto [it, fr] = overflow_known_.try_emplace(key, sum_.size());
            off_val = it->second; fresh = fr;
        }
        if (fresh) {
            const size_t start = sum_.size();
            sum_.resize(start + n, 0.0);
            for (size_t q = 0; q < ion_.size(); ++q) {
                if (ion_[q].type != type) continue;
                const double mz = ion_[q].at + moved / ion_[q].charge;
                sum_[start + static_cast<size_t>(ion_[q].bond)] += odds(q, strongest(mz, peak_[q]), mz) - own_[q];
            }
            for (size_t k = 1; k < n; ++k) sum_[start + k] += sum_[start + k - 1];
        }
        const double* s = sum_.data() + off_val;
        return s[last] - s[first - 1];
    }
};

} // namespace relatives
} // namespace cupella

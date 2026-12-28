#pragma once
// The fragment-spectrum model that a run learns from its own confident matches.
//
// A fragment spectrum of a peptide is a draw of ion counts from a categorical distribution over its b and y
// ions, p_i = softmax(f(context of ion i)). f is an additive start (residue on either side of the broken bond,
// ion number by type and charge, phosphate loss) plus boosted trees. Both are fitted by the exact gradient of
// the conditional multinomial likelihood, g = p - y and h = p (1 - p) within each spectrum. Held-out peptide
// families choose the number of trees. With few spectra the ridge pulls f towards zero, that is towards a
// uniform spectrum, so no minimum run size is needed.
#include "boosting.hpp"
#include "chemistry.hpp"
#include "fragment_peaks.hpp"
#include "mzml_reader.hpp"
#include "spec_net.hpp"
#include "spec_attn.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

// Residue masses including static modifications, and static terminal masses.
struct ResidueMasses {
    std::array<double, 128> aa{};
    double nterm = 0.0;
    double cterm = 0.0;
};

// Peptide-spectrum matches in columns. Variable modifications are n x n_mod arrays; a position < 0 means none.
struct MatchBatch {
    int64_t n = 0;
    const int32_t* spec = nullptr;
    const char* residues = nullptr;
    const int64_t* offset = nullptr;
    const int32_t* charge = nullptr;
    const int16_t* mod_pos = nullptr;
    const double* mod_mass = nullptr;
    int n_mod = 0;
    const double* mod_move = nullptr;       // how far a decoy displaces the modification; null: nowhere
    const uint8_t* stays = nullptr;         // modifications of phosphate mass that cannot leave as phosphoric acid; null: those not on S or T
    bool open_sites = false;                // which of S, T and Y carry the phosphates is not known: ions that depend on it are left out
};

namespace spectrum_model {

constexpr int kMaxLength = 127;
constexpr int kMaxFragmentCharge = 2;       // the search scores singly and doubly charged fragments
constexpr int kContext = 26;                // columns that describe one ion
constexpr int kMeasures = 9;                // columns that describe the agreement of one match
constexpr int kResidues = 21;               // twenty amino acids and "other or none"
constexpr int kNumbers = 16;                // ion numbers of 15 and more share one entry
constexpr int kNumberKeys = 2 * (kMaxFragmentCharge + 1) * kNumbers;

inline int residue_index(char c) noexcept {
    static const std::array<int8_t, 128> table = [] {
        std::array<int8_t, 128> t{};
        t.fill(static_cast<int8_t>(kResidues - 1));
        const char* order = "ACDEFGHIKLMNPQRSTVWY";
        for (int i = 0; i < kResidues - 1; ++i) t[static_cast<size_t>(order[i])] = static_cast<int8_t>(i);
        return t;
    }();
    return table[static_cast<size_t>(c) & 127U];
}

// Kyte-Doolittle hydropathy in the order of residue_index.
inline float hydropathy(int residue) noexcept {
    static constexpr float table[kResidues] = {
        1.8f, 2.5f, -3.5f, -3.5f, 2.8f, -0.4f, -3.2f, 4.5f, -3.9f, 3.8f, 1.9f,
        -3.5f, -1.6f, -3.5f, -4.5f, -0.8f, -0.7f, 4.2f, -0.9f, -1.3f, 0.0f};
    return table[residue];
}

// One peptide with the running sums every ion context needs.
struct Peptide {
    int length = 0;
    int charge = 0;
    double total = 0.0;                          // residues and terminal static masses, without water
    double precursor_mz = 0.0;
    double moved = 0.0;                          // displacement of all modifications together
    std::array<int8_t, kMaxLength> residue{};
    std::array<double, kMaxLength> prefix{};     // mass of the first k + 1 residues with the N-terminal static mass
    std::array<double, kMaxLength> shift{};      // variable modification mass among the first k + 1 residues
    std::array<double, kMaxLength> move{};       // displacement of the modifications among the first k + 1 residues
    std::array<int16_t, kMaxLength> phospho{};   // phosphorylated S and T among the first k + 1 residues
    std::array<int16_t, kMaxLength> carrier{};   // S, T and Y without another modification among the first k + 1 residues
    std::array<int16_t, kMaxLength> tyrosine{};  // the Y of these
    int phosphates = 0;                          // on any residue
    bool open_sites = false;
    std::array<float, kMaxLength + 1> basic{};   // K, R and H among the first k residues

    bool load(const MatchBatch& b, int64_t i, const ResidueMasses& masses) noexcept {
        const char* seq = b.residues + b.offset[i];
        length = static_cast<int>(b.offset[i + 1] - b.offset[i]);
        charge = b.charge[i];
        if (length < 2 || length > kMaxLength || charge < 1) return false;
        double mass = masses.nterm, variable = 0.0;
        int16_t phos = 0, carriers = 0, tyrosines = 0;
        phosphates = 0;
        open_sites = b.open_sites;
        moved = 0.0;
        basic[0] = 0.0f;
        for (int k = 0; k < length; ++k) {
            const size_t uk = static_cast<size_t>(k);
            double delta = 0.0;
            bool other = false;
            for (int m = 0; m < b.n_mod; ++m) {
                const int64_t at = i * b.n_mod + m;
                if (b.mod_pos[at] != k) continue;
                delta += b.mod_mass[at];
                if (std::abs(b.mod_mass[at] - MASS_PHOSPHO) < 1e-3) ++phosphates; else other = true;
                if (b.mod_move != nullptr) moved += b.mod_move[at];
                if (std::abs(b.mod_mass[at] - MASS_PHOSPHO) < 1e-3 && (b.stays != nullptr ? b.stays[at] == 0 : seq[k] == 'S' || seq[k] == 'T')) ++phos;
            }
            residue[uk] = static_cast<int8_t>(residue_index(seq[k]));
            mass += masses.aa[static_cast<size_t>(seq[k]) & 127U] + delta;
            variable += delta;
            prefix[uk] = mass;
            shift[uk] = variable;
            move[uk] = moved;
            phospho[uk] = phos;
            if (!other && (seq[k] == 'S' || seq[k] == 'T' || seq[k] == 'Y')) { ++carriers; tyrosines = static_cast<int16_t>(tyrosines + (seq[k] == 'Y' ? 1 : 0)); }
            carrier[uk] = carriers;
            tyrosine[uk] = tyrosines;
            basic[uk + 1] = basic[uk] + ((seq[k] == 'K' || seq[k] == 'R' || seq[k] == 'H') ? 1.0f : 0.0f);
        }
        total = mass + masses.cterm;
        precursor_mz = (total + MASS_H2O + charge * MASS_PROTON) / charge;
        return true;
    }
    // Is this fragment the same wherever the phosphates sit? It must always hold equally many, and to lose one, at least one on S or T.
    inline bool settled(int type, int bond, bool loss) const noexcept {
        const size_t last = static_cast<size_t>(length - 1), at = static_cast<size_t>(bond - 1);
        const int inside = type == 0 ? carrier[at] : carrier[last] - carrier[at], outside = carrier[last] - inside;
        const int least = std::max(0, phosphates - outside), most = std::min(phosphates, inside);
        return least == most && (!loss || least > (type == 0 ? tyrosine[at] : tyrosine[last] - tyrosine[at]));
    }
    inline int before(int bond) const noexcept { return bond >= 1 ? residue[static_cast<size_t>(bond - 1)] : kResidues - 1; }
    inline int after(int bond) const noexcept { return bond < length ? residue[static_cast<size_t>(bond)] : kResidues - 1; }
};

struct Ion {
    double mz = 0.0;    // as the chemistry of the peptide gives it; the models see this one
    double at = 0.0;    // where the ion is looked for: `mz`, displaced for a decoy with a displaced modification
    int type = 0;       // 0 = b, 1 = y
    int charge = 1;
    int bond = 0;       // residues on the N-terminal side of the broken bond
    int number = 0;     // residues in the fragment
    int loss = 0;       // 1 = after loss of phosphoric acid
};

// Calls sink(ion) for every b and y ion, and for its phosphoric-acid loss when the fragment carries phospho-S/T. With open
// sites only for ions that are the same wherever the phosphates sit.
template <class Sink>
inline void for_each_ion(const Peptide& p, Sink&& sink) {
    const int max_charge = std::min(kMaxFragmentCharge, p.charge);
    const int all_phospho = p.phospho[static_cast<size_t>(p.length - 1)];
    for (int type = 0; type < 2; ++type) {
        for (int z = 1; z <= max_charge; ++z) {
            for (int bond = 1; bond < p.length; ++bond) {
                const size_t at = static_cast<size_t>(bond - 1);
                const double neutral = type == 0 ? p.prefix[at] : p.total - p.prefix[at] + MASS_H2O;
                const double move = (type == 0 ? p.move[at] : p.moved - p.move[at]) / z;
                const int phospho = type == 0 ? p.phospho[at] : all_phospho - p.phospho[at];
                Ion ion{(neutral + z * MASS_PROTON) / z, 0.0, type, z, bond, type == 0 ? bond : p.length - bond, 0};
                ion.at = ion.mz + move;
                if (!p.open_sites || p.settled(type, bond, false)) sink(ion);
                if (phospho > 0 && (!p.open_sites || p.settled(type, bond, true))) {
                    ion.mz = (neutral - MASS_H3PO4 + z * MASS_PROTON) / z;
                    ion.at = ion.mz + move;
                    ion.loss = 1;
                    sink(ion);
                }
            }
        }
    }
}

// The additive part of f. Its residue effects also serve the trees as a one-number code of each residue.
struct Additive {
    std::array<double, kNumberKeys> number{};
    std::array<double, 2 * kResidues> before{};
    std::array<double, 2 * kResidues> after{};
    std::array<double, 2> loss{};
    static inline size_t number_key(const Ion& i) noexcept {
        return static_cast<size_t>((i.type * (kMaxFragmentCharge + 1) + i.charge) * kNumbers + std::min(i.number, kNumbers - 1));
    }
    static inline size_t residue_key(const Ion& i, int residue) noexcept {
        return static_cast<size_t>(i.type * kResidues + residue);
    }
    inline double operator()(const Peptide& p, const Ion& i) const noexcept {
        return number[number_key(i)] + before[residue_key(i, p.before(i.bond))] + after[residue_key(i, p.after(i.bond))]
             + (i.loss != 0 ? loss[static_cast<size_t>(i.type)] : 0.0);
    }
};

inline void describe_ion(const Peptide& p, const Ion& ion, const Additive& a, float* x) noexcept {
    const size_t at = static_cast<size_t>(ion.bond - 1);
    const size_t last = static_cast<size_t>(p.length - 1);
    const int n1 = p.before(ion.bond), c1 = p.after(ion.bond), n2 = p.before(ion.bond - 1), c2 = p.after(ion.bond + 1);
    const float basic_all = p.basic[static_cast<size_t>(p.length)];
    const float basic_n = p.basic[static_cast<size_t>(ion.bond)];
    const float basic_in = ion.type == 0 ? basic_n : basic_all - basic_n;
    const double shift_in = ion.type == 0 ? p.shift[at] : p.shift[last] - p.shift[at];
    static const int proline = residue_index('P'), aspartate = residue_index('D'), glutamate = residue_index('E');
    x[0] = static_cast<float>(ion.type);
    x[1] = static_cast<float>(ion.charge);
    x[2] = static_cast<float>(ion.number);
    x[3] = static_cast<float>(p.length);
    x[4] = static_cast<float>(p.length - ion.number);
    x[5] = static_cast<float>(static_cast<double>(ion.bond) / p.length);
    x[6] = static_cast<float>(ion.mz);
    x[7] = static_cast<float>(ion.mz / p.precursor_mz);
    x[8] = static_cast<float>(p.charge);
    x[9] = basic_in;
    x[10] = basic_all - basic_in;
    x[11] = static_cast<float>(p.charge) - basic_all;            // mobile protons
    x[12] = static_cast<float>(a.before[Additive::residue_key(ion, n1)]);
    x[13] = static_cast<float>(a.after[Additive::residue_key(ion, c1)]);
    x[14] = static_cast<float>(a.before[Additive::residue_key(ion, n2)]);
    x[15] = static_cast<float>(a.after[Additive::residue_key(ion, c2)]);
    x[16] = hydropathy(n1);
    x[17] = hydropathy(c1);
    x[18] = n1 == proline ? 1.0f : 0.0f;
    x[19] = c1 == proline ? 1.0f : 0.0f;
    x[20] = (n1 == aspartate || n1 == glutamate) ? 1.0f : 0.0f;
    x[21] = hydropathy(p.residue[0]);
    x[22] = hydropathy(p.residue[last]);
    x[23] = static_cast<float>(shift_in);
    x[24] = static_cast<float>(p.shift[last] - shift_in);
    x[25] = static_cast<float>(ion.loss);
}

// Peaks of one spectrum, optionally without the peaks that another peptide has claimed.
struct Peaks {
    const double* mz = nullptr;
    const float* intensity = nullptr;
    int64_t n = 0;
    std::vector<double> own_mz;
    std::vector<float> own_intensity;

    void load(const SpectraRun& run, int32_t spec, const uint8_t* claimed) {
        const int64_t lo = run.offsets[static_cast<size_t>(spec)], hi = run.offsets[static_cast<size_t>(spec) + 1];
        if (claimed == nullptr) {
            mz = run.mz.data() + lo;
            intensity = run.intensity.data() + lo;
            n = hi - lo;
            return;
        }
        own_mz.clear();
        own_intensity.clear();
        for (int64_t p = lo; p < hi; ++p) {
            if (claimed[p] != 0) continue;
            own_mz.push_back(run.mz[static_cast<size_t>(p)]);
            own_intensity.push_back(run.intensity[static_cast<size_t>(p)]);
        }
        mz = own_mz.data();
        intensity = own_intensity.data();
        n = static_cast<int64_t>(own_mz.size());
    }
    inline float strongest(double theoretical_mz, const FragmentTolerance& tol) const noexcept {
        const double at = tol.centre(theoretical_mz), w = tol.half_width(at);
        float best = 0.0f;
        for (int64_t p = std::lower_bound(mz, mz + n, at - w) - mz; p < n && mz[p] <= at + w; ++p) best = std::max(best, intensity[p]);
        return best;
    }
    inline double current() const noexcept {
        double s = 0.0;
        for (int64_t p = 0; p < n; ++p) s += static_cast<double>(intensity[p]);
        return s;
    }
};

struct Model {
    Additive additive;
    ForestEvaluator forest;
    BoostReport report;
    spec_net::SpecConvModel spec_conv;
    spec_attn::SpecAttnModel spec_attn;
    double dispersion = 0.0;        // Pearson dispersion of the additive start
    int64_t n_spectra = 0;
    int64_t n_ions = 0;
};

inline void peptide_spec_tokens(const MatchBatch& b, int64_t i, const Peptide& p, std::vector<uint8_t>& tok) {
    const char* seq = b.residues + b.offset[i];
    tok.resize(static_cast<size_t>(p.length));
    for (int k = 0; k < p.length; ++k) {
        const int r = static_cast<int>(p.residue[static_cast<size_t>(k)]);
        uint8_t tk = (r >= 0 && r < 20) ? static_cast<uint8_t>(r + 1) : 0;
        for (int m = 0; m < b.n_mod; ++m) {
            const int64_t at = i * b.n_mod + m;
            if (b.mod_pos[at] != k) continue;
            const double dm = b.mod_mass[at];
            if (std::abs(dm - 15.994915) < 0.05 && seq[k] == 'M') tk = 21;
            else if (std::abs(dm - MASS_PHOSPHO) < 0.05) {
                if (seq[k] == 'S') tk = 22;
                else if (seq[k] == 'T') tk = 23;
                else if (seq[k] == 'Y') tk = 24;
            }
        }
        tok[static_cast<size_t>(k)] = tk;
    }
}

// Ions of the spectra used in a fit: range-limited, with their observed share of the matched intensity.
struct IonTable {
    std::vector<int32_t> match;
    std::vector<int64_t> offset{0};
    std::vector<float> share;
    std::vector<int32_t> number_key, before_key, after_key, loss_key;   // additive blocks; loss_key < 0 = no loss
    inline int64_t n_spectra() const noexcept { return static_cast<int64_t>(match.size()); }
    inline int64_t n_ions() const noexcept { return offset.back(); }
};

// Splits n items into runs of neighbours. `work(first, last, part)` may run on any thread; the parts are numbered in the order
// of the items, so that joining them gives the same as one pass over all.
template <class Work>
inline void in_parts(int64_t n, int64_t parts, [[maybe_unused]] int n_threads, const Work& work) {
#ifdef _OPENMP
    #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(dynamic, 1)
#endif
    for (int64_t k = 0; k < parts; ++k) work(n * k / parts, n * (k + 1) / parts, static_cast<size_t>(k));
}
constexpr int64_t kParts = 64;

inline std::pair<double, double> matched_mz_range(const SpectraRun& run, const MatchBatch& b, const std::vector<int32_t>& rows,
                                                  const ResidueMasses& masses, const FragmentTolerance& tol, int n_threads) {
    std::array<std::vector<double>, static_cast<size_t>(kParts)> found;
    in_parts(static_cast<int64_t>(rows.size()), kParts, n_threads, [&](int64_t first, int64_t last, size_t part) {
        Peptide p;
        Peaks peaks;
        for (int64_t r = first; r < last; ++r) {
            const int32_t i = rows[static_cast<size_t>(r)];
            if (!p.load(b, i, masses)) continue;
            peaks.load(run, b.spec[i], nullptr);
            for_each_ion(p, [&](const Ion& ion) { if (peaks.strongest(ion.mz, tol) > 0.0f) found[part].push_back(ion.mz); });
        }
    });
    std::vector<double> seen;
    for (const auto& f : found) seen.insert(seen.end(), f.begin(), f.end());
    if (seen.empty()) {
        // Fall back to the acquired MS2 peak m/z span of the run so an untrained prior model
        // still evaluates observed fragments instead of skipping every ion.
        double lo_f = std::numeric_limits<double>::infinity();
        double hi_f = -std::numeric_limits<double>::infinity();
        for (int64_t i = 0; i < b.n; ++i) {
            const int32_t s = b.spec[i];
            if (s < 0 || static_cast<int64_t>(s) >= run.n_spectra) continue;
            const int64_t p0 = run.offsets[static_cast<size_t>(s)];
            const int64_t p1 = run.offsets[static_cast<size_t>(s) + 1];
            if (p0 < p1) {
                lo_f = std::min(lo_f, run.mz[static_cast<size_t>(p0)]);
                hi_f = std::max(hi_f, run.mz[static_cast<size_t>(p1 - 1)]);
            }
        }
        if (!(lo_f <= hi_f)) {
            for (int64_t s = 0; s < run.n_spectra; ++s) {
                if (run.ms_level[static_cast<size_t>(s)] != 2) continue;
                const int64_t p0 = run.offsets[static_cast<size_t>(s)];
                const int64_t p1 = run.offsets[static_cast<size_t>(s) + 1];
                if (p0 < p1) {
                    lo_f = std::min(lo_f, run.mz[static_cast<size_t>(p0)]);
                    hi_f = std::max(hi_f, run.mz[static_cast<size_t>(p1 - 1)]);
                }
            }
        }
        return (lo_f <= hi_f) ? std::pair<double, double>{lo_f, hi_f} : std::pair<double, double>{0.0, 0.0};
    }
    // The 0.1% tails are chance matches outside the acquired range.
    const auto quantile = [&](double q) {
        auto at = seen.begin() + static_cast<std::ptrdiff_t>(q * static_cast<double>(seen.size() - 1));
        std::nth_element(seen.begin(), at, seen.end());
        return *at;
    };
    const double lo = quantile(0.001), hi = quantile(0.999);
    return {lo, hi};
}

inline IonTable collect_ions(const SpectraRun& run, const MatchBatch& b, const int32_t* rows, int64_t n_rows, const ResidueMasses& masses,
                             const FragmentTolerance& tol, double lo, double hi) {
    IonTable t;
    Peptide p;
    Peaks peaks;
    std::vector<float> observed;
    for (int64_t r = 0; r < n_rows; ++r) {
        const int32_t i = rows[r];
        if (!p.load(b, i, masses)) continue;
        peaks.load(run, b.spec[i], nullptr);
        observed.clear();
        double sum = 0.0;
        const size_t start = t.number_key.size();
        for_each_ion(p, [&](const Ion& ion) {
            if (ion.mz < lo || ion.mz > hi) return;
            const float v = peaks.strongest(ion.mz, tol);
            observed.push_back(v);
            sum += static_cast<double>(v);
            t.number_key.push_back(static_cast<int32_t>(Additive::number_key(ion)));
            t.before_key.push_back(static_cast<int32_t>(Additive::residue_key(ion, p.before(ion.bond))));
            t.after_key.push_back(static_cast<int32_t>(Additive::residue_key(ion, p.after(ion.bond))));
            t.loss_key.push_back(ion.loss != 0 ? ion.type : -1);
        });
        if (observed.size() < 2 || !(sum > 0.0)) {
            for (auto* k : {&t.number_key, &t.before_key, &t.after_key, &t.loss_key}) k->resize(start);
            continue;
        }
        for (float v : observed) t.share.push_back(static_cast<float>(static_cast<double>(v) / sum));
        t.match.push_back(i);
        t.offset.push_back(static_cast<int64_t>(t.share.size()));
    }
    return t;
}

inline IonTable collect_ions(const SpectraRun& run, const MatchBatch& b, const std::vector<int32_t>& rows, const ResidueMasses& masses,
                             const FragmentTolerance& tol, double lo, double hi, int n_threads) {
    std::array<IonTable, static_cast<size_t>(kParts)> found;
    in_parts(static_cast<int64_t>(rows.size()), kParts, n_threads, [&](int64_t first, int64_t last, size_t part) {
        found[part] = collect_ions(run, b, rows.data() + first, last - first, masses, tol, lo, hi);
    });
    IonTable t;
    for (const IonTable& f : found) {
        const int64_t before = t.offset.back();
        for (size_t k = 1; k < f.offset.size(); ++k) t.offset.push_back(before + f.offset[k]);
        t.share.insert(t.share.end(), f.share.begin(), f.share.end());
        for (auto key : {&IonTable::match, &IonTable::number_key, &IonTable::before_key, &IonTable::after_key, &IonTable::loss_key}) (t.*key).insert((t.*key).end(), (f.*key).begin(), (f.*key).end());
    }
    return t;
}

// Softmax of f within each spectrum.
inline void shares_of(const IonTable& t, const std::vector<double>& f, std::vector<double>& p, int n_threads) {
    p.resize(f.size());
    in_parts(t.n_spectra(), kParts, n_threads, [&](int64_t first, int64_t last, size_t) {
        for (int64_t g = first; g < last; ++g) {
            const size_t a = static_cast<size_t>(t.offset[static_cast<size_t>(g)]), e = static_cast<size_t>(t.offset[static_cast<size_t>(g) + 1]);
            double top = -std::numeric_limits<double>::infinity(), sum = 0.0;
            for (size_t i = a; i < e; ++i) top = std::max(top, f[i]);
            for (size_t i = a; i < e; ++i) { p[i] = std::exp(f[i] - top); sum += p[i]; }
            for (size_t i = a; i < e; ++i) p[i] /= sum;
        }
    });
}

inline std::vector<double> additive_scores(const IonTable& t, const Additive& a, int n_threads) {
    std::vector<double> f(static_cast<size_t>(t.n_ions()));
    in_parts(t.n_ions(), kParts, n_threads, [&](int64_t first, int64_t last, size_t) {
        for (size_t i = static_cast<size_t>(first); i < static_cast<size_t>(last); ++i) {
            f[i] = a.number[static_cast<size_t>(t.number_key[i])] + a.before[static_cast<size_t>(t.before_key[i])] + a.after[static_cast<size_t>(t.after_key[i])]
                 + (t.loss_key[i] >= 0 ? a.loss[static_cast<size_t>(t.loss_key[i])] : 0.0);
        }
    });
    return f;
}

// Block Newton steps for the ridge-penalised additive model, damped, until no effect moves by more than 0.01.
inline Additive fit_additive(const IonTable& t, int n_threads) {
    constexpr double ridge = 5.0, damping = 0.7, largest_step = 1.5, converged = 0.01;
    constexpr int max_sweeps = 50;
    Additive a;
    std::vector<double> f(static_cast<size_t>(t.n_ions()), 0.0), p, step;
    double* const effect[4] = {a.number.data(), a.before.data(), a.after.data(), a.loss.data()};
    const std::vector<int32_t>* const key[4] = {&t.number_key, &t.before_key, &t.after_key, &t.loss_key};
    const size_t size[4] = {a.number.size(), a.before.size(), a.after.size(), a.loss.size()};
    // The ions of every effect in their order: every effect sums over its own ions, whichever thread does it.
    std::array<std::vector<int64_t>, 4> start;
    std::array<std::vector<int32_t>, 4> ions;
    in_parts(4, 4, n_threads, [&](int64_t first, int64_t, size_t) {
        const size_t block = static_cast<size_t>(first);
        start[block].assign(size[block] + 1, 0);
        for (int32_t k : *key[block]) if (k >= 0) ++start[block][static_cast<size_t>(k) + 1];
        for (size_t k = 0; k < size[block]; ++k) start[block][k + 1] += start[block][k];
        ions[block].resize(static_cast<size_t>(start[block].back()));
        std::vector<int64_t> next(start[block].begin(), start[block].end() - 1);
        for (size_t i = 0; i < key[block]->size(); ++i) {
            const int32_t k = (*key[block])[i];
            if (k >= 0) ions[block][static_cast<size_t>(next[static_cast<size_t>(k)]++)] = static_cast<int32_t>(i);
        }
    });
    for (int sweep = 0; sweep < max_sweeps && !f.empty(); ++sweep) {
        double moved = 0.0;
        for (size_t block = 0; block < 4; ++block) {
            shares_of(t, f, p, n_threads);
            step.assign(size[block], 0.0);
            const int64_t n_effects = static_cast<int64_t>(size[block]);
            in_parts(n_effects, n_effects, n_threads, [&](int64_t first, int64_t, size_t k) {
                double g = 0.0, h = 0.0;
                for (int64_t q = start[block][static_cast<size_t>(first)]; q < start[block][static_cast<size_t>(first) + 1]; ++q) {
                    const size_t i = static_cast<size_t>(ions[block][static_cast<size_t>(q)]);
                    g += static_cast<double>(t.share[i]) - p[i];
                    h += p[i] * (1.0 - p[i]);
                }
                step[k] = damping * std::clamp((g - ridge * effect[block][k]) / (h + ridge), -largest_step, largest_step);
            });
            for (size_t k = 0; k < size[block]; ++k) {
                effect[block][k] += step[k];
                moved = std::max(moved, std::abs(step[k]));
            }
            in_parts(t.n_ions(), kParts, n_threads, [&](int64_t first, int64_t last, size_t) {
                for (size_t i = static_cast<size_t>(first); i < static_cast<size_t>(last); ++i) {
                    const int32_t k = (*key[block])[i];
                    if (k >= 0) f[i] += step[static_cast<size_t>(k)];
                }
            });
        }
        if (moved < converged) break;
    }
    return a;
}

inline std::vector<float> context_matrix(const MatchBatch& b, const IonTable& t, const ResidueMasses& masses, const Additive& a,
                                         double lo, double hi, [[maybe_unused]] int n_threads) {
    std::vector<float> x(static_cast<size_t>(t.n_ions()) * kContext);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(static)
#endif
    for (int64_t g = 0; g < t.n_spectra(); ++g) {
        Peptide p;
        if (!p.load(b, t.match[static_cast<size_t>(g)], masses)) continue;
        float* row = x.data() + static_cast<size_t>(t.offset[static_cast<size_t>(g)]) * kContext;
        for_each_ion(p, [&](const Ion& ion) {
            if (ion.mz < lo || ion.mz > hi) return;
            describe_ion(p, ion, a, row);
            row += kContext;
        });
    }
    return x;
}

// Gradient of the conditional multinomial likelihood; every spectrum weighs 1 / dispersion.
struct WithinSpectrumLoss {
    const IonTable* table;
    double weight;
    inline bool operator()(int t, int workers, const double* raw, hgb_detail::Gradient* out) const noexcept {
        const int n = static_cast<int>(table->n_spectra());
        for (int g = hgb_detail::lower_bound_of(n, workers, t); g < hgb_detail::lower_bound_of(n, workers, t + 1); ++g) {
            const int64_t a = table->offset[static_cast<size_t>(g)], e = table->offset[static_cast<size_t>(g) + 1];
            double top = -std::numeric_limits<double>::infinity(), sum = 0.0;
            for (int64_t i = a; i < e; ++i) top = std::max(top, raw[i]);
            if (!std::isfinite(top)) return false;
            for (int64_t i = a; i < e; ++i) sum += std::exp(raw[i] - top);
            for (int64_t i = a; i < e; ++i) {
                const double p = std::exp(raw[i] - top) / sum;
                out[i].g = static_cast<float>(weight * (p - static_cast<double>(table->share[static_cast<size_t>(i)])));
                out[i].h = static_cast<float>(weight * std::max(p * (1.0 - p), 1e-9));
            }
        }
        return true;
    }
};

inline std::vector<double> deviances(const IonTable& t, const std::vector<double>& f, int n_threads) {
    std::vector<double> p, d(static_cast<size_t>(t.n_spectra()), 0.0);
    shares_of(t, f, p, n_threads);
    in_parts(t.n_spectra(), kParts, n_threads, [&](int64_t first, int64_t last, size_t) {
        for (int64_t g = first; g < last; ++g) {
            for (int64_t i = t.offset[static_cast<size_t>(g)]; i < t.offset[static_cast<size_t>(g) + 1]; ++i) {
                const double y = static_cast<double>(t.share[static_cast<size_t>(i)]);
                if (y > 0.0) d[static_cast<size_t>(g)] -= y * std::log(std::max(p[static_cast<size_t>(i)], 1e-300));
            }
        }
    });
    return d;
}

inline spec_net::SpecDataset build_spec_dataset(
    const MatchBatch& b, const IonTable& t, const ResidueMasses& masses,
    const Model& m, const float* x_ctx, double lo, double hi, int n_threads
) {
    spec_net::SpecDataset ds;
    ds.base_f = additive_scores(t, m.additive, n_threads);
    add_forest(m.forest, x_ctx, t.n_ions(), kContext, ds.base_f.data(), n_threads);
    ds.share = t.share;
    ds.bond.resize(ds.share.size(), 1);
    ds.slot.resize(ds.share.size(), 0);
    ds.pep.resize(static_cast<size_t>(t.n_spectra()));
    in_parts(t.n_spectra(), kParts, n_threads, [&](int64_t first, int64_t last, size_t) {
        Peptide p;
        for (int64_t g = first; g < last; ++g) {
            const int32_t row = t.match[static_cast<size_t>(g)];
            if (!p.load(b, row, masses)) continue;
            spec_net::SpecSample& sp = ds.pep[static_cast<size_t>(g)];
            peptide_spec_tokens(b, row, p, sp.tok);
            sp.charge = p.charge;
            sp.has_phospho = p.phospho[static_cast<size_t>(p.length - 1)] > 0 ? 1 : 0;
            sp.basic_pref.assign(p.basic.begin(), p.basic.begin() + p.length + 1);
            sp.ion_begin = t.offset[static_cast<size_t>(g)];
            sp.ion_end = t.offset[static_cast<size_t>(g) + 1];
            int64_t cur = sp.ion_begin;
            for_each_ion(p, [&](const Ion& ion) {
                if (ion.mz < lo || ion.mz > hi) return;
                if (cur < sp.ion_end) {
                    ds.bond[static_cast<size_t>(cur)] = static_cast<int16_t>(ion.bond);
                    ds.slot[static_cast<size_t>(cur)] = static_cast<int8_t>(std::max(0, spec_net::ion_slot(ion.type, ion.charge, ion.loss)));
                    ++cur;
                }
            });
        }
    });
    std::erase_if(ds.pep, [](const spec_net::SpecSample& sp) { return sp.tok.empty(); });
    return ds;
}


struct PendingAttnFit {
    spec_net::SpecDataset ds_tr, ds_va;
    std::vector<double> p_ref_val;
    bool ready = false;
};

inline Model fit(const SpectraRun& run, const MatchBatch& b, const std::vector<int32_t>& train, const std::vector<int32_t>& held,
                 const ResidueMasses& masses, const FragmentTolerance& tol, double lo, double hi, const BoostOptions& opt, int n_threads, bool use_attention = false,
                 PendingAttnFit* pending_attn = nullptr) {
    Model m;
    const IonTable t = collect_ions(run, b, train, masses, tol, lo, hi, n_threads), v = collect_ions(run, b, held, masses, tol, lo, hi, n_threads);
    m.n_spectra = t.n_spectra();
    m.n_ions = t.n_ions();
    m.additive = fit_additive(t, n_threads);
    const std::vector<double> start = additive_scores(t, m.additive, n_threads);
    std::vector<double> p;
    shares_of(t, start, p, n_threads);
    double pearson = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double e = static_cast<double>(t.share[i]) - p[i];
        pearson += e * e / std::max(p[i], 1e-3);
    }
    m.dispersion = pearson / static_cast<double>(std::max<int64_t>(1, t.n_ions() - t.n_spectra()));
    const std::vector<float> x = context_matrix(b, t, masses, m.additive, lo, hi, n_threads);
    const std::vector<float> xv = context_matrix(b, v, masses, m.additive, lo, hi, n_threads);
    const std::vector<double> start_v = additive_scores(v, m.additive, n_threads);
    const HgbModel trees = boost_from(start, x.data(), kContext, WithinSpectrumLoss{&t, 1.0 / std::max(m.dispersion, 1e-3)},
                                      xv.data(), start_v, [&](const std::vector<double>& f) { return deviances(v, f, n_threads); },
                                      opt, n_threads, m.report);
    m.forest.prepare(trees, 0, kContext);
    if (t.n_spectra() >= 200 && v.n_spectra() >= 40) {
        spec_net::SpecDataset ds_tr = build_spec_dataset(b, t, masses, m, x.data(), lo, hi, n_threads);
        spec_net::SpecDataset ds_va = build_spec_dataset(b, v, masses, m, xv.data(), lo, hi, n_threads);
        m.spec_conv = spec_net::fit_spec_conv(ds_tr, ds_va, n_threads);
        if (use_attention && ds_tr.pep.size() >= 400 && ds_va.pep.size() >= 60) {
            std::vector<double> p_ref_val(ds_va.share.size(), 0.0);
            spec_net::Scratch sc_ref;
            for (const auto& sp : ds_va.pep) {
                const int L = static_cast<int>(sp.tok.size());
                const int64_t a = sp.ion_begin, e = sp.ion_end;
                if (L < 2 || e <= a) continue;
                if (m.spec_conv.valid)
                    m.spec_conv.forward_peptide(sp.tok.data(), L, sp.charge, sp.has_phospho, sp.basic_pref.data(), sc_ref);
                double top = -std::numeric_limits<double>::infinity();
                for (int64_t i = a; i < e; ++i) {
                    double fi = ds_va.base_f[static_cast<size_t>(i)];
                    if (m.spec_conv.valid) {
                        const int bi = static_cast<int>(ds_va.bond[static_cast<size_t>(i)]) - 1;
                        const int sl = static_cast<int>(ds_va.slot[static_cast<size_t>(i)]);
                        if (bi >= 0 && bi < L - 1 && sl >= 0 && sl < spec_net::kSlots)
                            fi += static_cast<double>(sc_ref.bond_out[static_cast<size_t>(bi * spec_net::kSlots + sl)]);
                    }
                    p_ref_val[static_cast<size_t>(i)] = fi;
                    top = std::max(top, fi);
                }
                double s_exp = 0.0;
                for (int64_t i = a; i < e; ++i) {
                    p_ref_val[static_cast<size_t>(i)] = std::exp(p_ref_val[static_cast<size_t>(i)] - top);
                    s_exp += p_ref_val[static_cast<size_t>(i)];
                }
                const double inv = 1.0 / std::max(1e-300, s_exp);
                for (int64_t i = a; i < e; ++i) p_ref_val[static_cast<size_t>(i)] *= inv;
            }
            ds_tr.base_f = start;
            ds_va.base_f = start_v;
            if (pending_attn) {
                pending_attn->ds_tr = std::move(ds_tr);
                pending_attn->ds_va = std::move(ds_va);
                pending_attn->p_ref_val = std::move(p_ref_val);
                pending_attn->ready = true;
            } else {
                m.spec_attn = spec_attn::fit_spec_attn(ds_tr, ds_va, p_ref_val, n_threads);
            }
        }
    }
    return m;
}

// Spectral angle, 1 = identical, 0 = orthogonal, from sums over square-root intensities.
inline double spectral_angle(double pp, double yy, double py) noexcept {
    if (!(pp > 0.0) || !(yy > 0.0)) return 0.0;
    return 1.0 - 2.0 * std::acos(std::clamp(py / std::sqrt(pp * yy), 0.0, 1.0)) / 3.141592653589793;
}

// Log intensities, up to a constant, of the ions of up to kTogether peptides. The ions of peptides that share a model go
// through its trees in common blocks.
struct IonBatch {
    static constexpr int64_t kTogether = 64;
    struct Ions { std::vector<float> x; std::vector<double> f; std::vector<double> f_add; std::vector<float> prob; std::vector<Ion> ion; };
    struct Range { size_t first = 0; int n = 0; };
    std::vector<Ions> of_model;
    std::array<Range, kTogether> range;         // of peptide first + k, in the arrays of its model

    struct CachedPep {
        std::array<uint8_t, kMaxLength> tok{};
        std::array<float, kMaxLength + 1> basic{};
        int length = 0, charge = 0, has_phospho = 0;
        bool ok = false;
    };
    std::array<CachedPep, kTogether> cached_pep_{};

    void predict(const MatchBatch& b, int64_t first, int64_t last, const std::vector<Model>& models, const int32_t* fold, const ResidueMasses& masses, double lo, double hi, bool want_log_f = true) {
        of_model.resize(models.size());
        bool any_conv = false, any_attn = false;
        for (const Model& m : models) {
            if (m.spec_conv.valid) any_conv = true;
            if (m.spec_attn.valid && m.spec_attn.alpha > 0.0) any_attn = true;
        }
        for (Ions& e : of_model) { e.x.clear(); e.f.clear(); e.f_add.clear(); e.prob.clear(); e.ion.clear(); }
        for (int64_t i = first; i < last; ++i) {
            const size_t slot_k = static_cast<size_t>(i - first);
            CachedPep& cp = cached_pep_[slot_k];
            cp.ok = false;
            Ions& e = of_model[static_cast<size_t>(fold[i])];
            const Model& m = models[static_cast<size_t>(fold[i])];
            Range& r = range[slot_k];
            r = {e.f.size(), 0};
            if (!peptide_.load(b, i, masses)) continue;
            for_each_ion(peptide_, [&](const Ion& ion) {
                if (ion.mz < lo || ion.mz > hi) return;
                e.x.resize(e.x.size() + kContext);
                describe_ion(peptide_, ion, m.additive, e.x.data() + e.x.size() - kContext);
                const double fa = m.additive(peptide_, ion);
                e.f.push_back(fa);
                if (any_attn) e.f_add.push_back(fa);
                e.ion.push_back(ion);
            });
            r.n = static_cast<int>(e.f.size() - r.first);
            if (r.n > 0 && (any_conv || any_attn)) {
                peptide_spec_tokens(b, i, peptide_, tok_buf_);
                cp.length = peptide_.length;
                cp.charge = peptide_.charge;
                cp.has_phospho = peptide_.phospho[static_cast<size_t>(peptide_.length - 1)] > 0 ? 1 : 0;
                std::memcpy(cp.tok.data(), tok_buf_.data(), static_cast<size_t>(cp.length));
                std::memcpy(cp.basic.data(), peptide_.basic.data(), static_cast<size_t>(cp.length + 1) * sizeof(float));
                cp.ok = true;
            }
        }
        for (size_t k = 0; k < models.size(); ++k) {
            Ions& e = of_model[k];
            for (size_t a = 0; a < e.f.size(); a += ForestEvaluator::kBlock)
                models[k].forest.add(e.x.data() + a * kContext, static_cast<int>(std::min<size_t>(ForestEvaluator::kBlock, e.f.size() - a)), e.f.data() + a, scratch_);
        }
        if (any_conv) {
            for (int64_t i = first; i < last; ++i) {
                const size_t slot_k = static_cast<size_t>(i - first);
                const CachedPep& cp = cached_pep_[slot_k];
                const Model& m = models[static_cast<size_t>(fold[i])];
                const Range& r = range[slot_k];
                if (!m.spec_conv.valid || r.n == 0 || !cp.ok) continue;
                m.spec_conv.forward_peptide(cp.tok.data(), cp.length, cp.charge, cp.has_phospho, cp.basic.data(), conv_scratch_);
                Ions& e = of_model[static_cast<size_t>(fold[i])];
                for (int q = 0; q < r.n; ++q) {
                    const Ion& ion = e.ion[r.first + static_cast<size_t>(q)];
                    const int sl = spec_net::ion_slot(ion.type, ion.charge, ion.loss);
                    if (sl >= 0 && ion.bond >= 1 && ion.bond < cp.length)
                        e.f[r.first + static_cast<size_t>(q)] += static_cast<double>(conv_scratch_.bond_out[(ion.bond - 1) * spec_net::kSlots + sl]);
                }
            }
        }
        if (any_attn) {
            for (size_t mk = 0; mk < models.size(); ++mk) {
                const Model& m = models[mk];
                if (!m.spec_attn.valid || !(m.spec_attn.alpha > 0.0)) continue;
                Ions& e = of_model[mk];
                if (!want_log_f) e.prob.assign(e.f.size(), 0.0f);
                std::array<spec_attn::PepItem, kTogether> items{};
                std::array<size_t, kTogether> slot_of{};
                int n_it = 0;
                for (int64_t i = first; i < last; ++i) {
                    if (static_cast<size_t>(fold[i]) != mk) continue;
                    const size_t slot_k = static_cast<size_t>(i - first);
                    const CachedPep& cp = cached_pep_[slot_k];
                    if (range[slot_k].n == 0 || !cp.ok) continue;
                    items[static_cast<size_t>(n_it)] = {cp.tok.data(), cp.basic.data(), cp.length, cp.charge, cp.has_phospho, 0};
                    slot_of[static_cast<size_t>(n_it)] = slot_k;
                    ++n_it;
                }
                if (n_it == 0) continue;
                m.spec_attn.forward_batch(items.data(), n_it, attn_scratch_);
                const float w0_f = static_cast<float>(1.0 - m.spec_attn.alpha), w1_f = static_cast<float>(m.spec_attn.alpha);
                for (int p = 0; p < n_it; ++p) {
                    const size_t slot_k = slot_of[static_cast<size_t>(p)];
                    const Range& r = range[slot_k];
                    const int L_attn = std::min(items[static_cast<size_t>(p)].L_raw, spec_attn::kMaxLen);
                    const float* bond_logits = attn_scratch_.bond_out.data() + items[static_cast<size_t>(p)].bond_off * spec_net::kSlots;
                    p_conv_f_.resize(static_cast<size_t>(r.n));
                    p_attn_f_.resize(static_cast<size_t>(r.n));
                    float top_c = -std::numeric_limits<float>::infinity(), top_a = -std::numeric_limits<float>::infinity();
                    for (int q = 0; q < r.n; ++q) {
                        const size_t u = r.first + static_cast<size_t>(q);
                        const float fc = static_cast<float>(e.f[u]);
                        float fa = static_cast<float>(e.f_add[u]);
                        const Ion& ion = e.ion[u];
                        const int sl = spec_net::ion_slot(ion.type, ion.charge, ion.loss);
                        if (sl >= 0 && ion.bond >= 1 && ion.bond < L_attn)
                            fa += bond_logits[(ion.bond - 1) * spec_net::kSlots + sl];
                        p_conv_f_[static_cast<size_t>(q)] = fc;
                        p_attn_f_[static_cast<size_t>(q)] = fa;
                        if (fc > top_c) top_c = fc;
                        if (fa > top_a) top_a = fa;
                    }
                    if (!std::isfinite(top_c)) top_c = 0.0f;
                    if (!std::isfinite(top_a)) top_a = 0.0f;
                    float sc_sum = 0.0f, sa_sum = 0.0f;
                    for (int q = 0; q < r.n; ++q) {
                        const size_t uq = static_cast<size_t>(q);
                        p_conv_f_[uq] = spec_attn::fast_exp_neg(p_conv_f_[uq] - top_c);
                        p_attn_f_[uq] = spec_attn::fast_exp_neg(p_attn_f_[uq] - top_a);
                        sc_sum += p_conv_f_[uq];
                        sa_sum += p_attn_f_[uq];
                    }
                    const float inv_c = 1.0f / std::max(1e-30f, sc_sum), inv_a = 1.0f / std::max(1e-30f, sa_sum);
                    if (want_log_f) {
                        for (int q = 0; q < r.n; ++q) {
                            const size_t uq = static_cast<size_t>(q);
                            const double pb = static_cast<double>(w0_f * (p_conv_f_[uq] * inv_c) + w1_f * (p_attn_f_[uq] * inv_a));
                            e.f[r.first + uq] = std::log(std::max(1e-30, pb));
                        }
                    } else {
                        for (int q = 0; q < r.n; ++q) {
                            const size_t uq = static_cast<size_t>(q);
                            e.prob[r.first + uq] = w0_f * (p_conv_f_[uq] * inv_c) + w1_f * (p_attn_f_[uq] * inv_a);
                        }
                    }
                }
            }
        }
    }

private:
    Peptide peptide_;
    ForestEvaluator::Scratch scratch_;
    std::vector<uint8_t> tok_buf_;
    spec_net::Scratch conv_scratch_;
    spec_attn::Scratch attn_scratch_;
    std::vector<float> p_conv_f_, p_attn_f_;
};

// Agreement of one match with its predicted spectrum. Nine measures: spectral angle over all ions, over the ten
// strongest predicted ions, cosine, divergence, predicted share of missing ions, explained share of the ion current,
// spread of the log ratios, and the spectral angle of b and of y ions alone.
//   f: log intensity of every ion up to a constant, on return its predicted share; y: observed intensity
inline void measure(double* f, const double* y, const Ion* ion, int n, double current, std::vector<int>& order, float* o) {
    double top = -std::numeric_limits<double>::infinity(), sum = 0.0, matched = 0.0;
    for (int k = 0; k < n; ++k) top = std::max(top, f[k]);
    for (int k = 0; k < n; ++k) { f[k] = std::exp(f[k] - top); sum += f[k]; }
    for (int k = 0; k < n; ++k) { f[k] /= sum; matched += y[k]; }
    const double unit = 1.0 / std::max(matched, 1e-30);
    double pp[2] = {0, 0}, yy[2] = {0, 0}, py[2] = {0, 0}, dot = 0, p2 = 0, y2 = 0, divergence = 0, missing = 0;
    for (int k = 0; k < n; ++k) {
        const int c = ion[k].type;
        const double s = y[k] * unit;
        pp[c] += f[k]; yy[c] += s; py[c] += std::sqrt(f[k] * s);
        dot += f[k] * s; p2 += f[k] * f[k]; y2 += s * s;
        if (s > 0.0) divergence += s * (std::log(s) - std::log(std::max(f[k], 1e-9)));
        else missing += f[k];
    }
    order.resize(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    const int strongest = std::min(10, n);
    std::partial_sort(order.begin(), order.begin() + strongest, order.end(), [&](int u, int v) { return f[u] != f[v] ? f[u] > f[v] : u < v; });
    double tp = 0, ty = 0, tpy = 0, weight = 0, mean = 0, spread = 0;
    const auto log_ratio = [&](int u) { return std::log(y[u] * unit) - std::log(std::max(f[u], 1e-9)); };
    for (int k = 0; k < strongest; ++k) {
        const int u = order[static_cast<size_t>(k)];
        const double s = y[u] * unit;
        tp += f[u]; ty += s; tpy += std::sqrt(f[u] * s);
        if (s > 0.0) { weight += f[u]; mean += f[u] * log_ratio(u); }
    }
    if (weight > 0.0) {
        mean /= weight;
        for (int k = 0; k < strongest; ++k) {
            const int u = order[static_cast<size_t>(k)];
            if (y[u] * unit > 0.0) { const double e = log_ratio(u) - mean; spread += f[u] * e * e; }
        }
        spread = std::sqrt(spread / weight);
    }
    o[0] = static_cast<float>(spectral_angle(pp[0] + pp[1], yy[0] + yy[1], py[0] + py[1]));
    o[1] = static_cast<float>(spectral_angle(tp, ty, tpy));
    o[2] = y2 > 0.0 ? static_cast<float>(dot / std::sqrt(p2 * y2)) : 0.0f;
    o[3] = static_cast<float>(std::min(20.0, divergence));
    o[4] = static_cast<float>(missing);
    o[5] = static_cast<float>(matched / std::max(current, 1e-30));
    o[6] = static_cast<float>(spread);
    o[7] = static_cast<float>(spectral_angle(pp[0], yy[0], py[0]));
    o[8] = static_cast<float>(spectral_angle(pp[1], yy[1], py[1]));
}

// Agreement of every match with the spectrum that the model of its fold predicts.
inline void agreement(const SpectraRun& run, const MatchBatch& b, const std::vector<Model>& models, const int32_t* fold, const uint8_t* claimed,
                      const ResidueMasses& masses, const FragmentTolerance& tol, double lo, double hi, float* out, [[maybe_unused]] int n_threads) {
    const int64_t n_groups = (b.n + IonBatch::kTogether - 1) / IonBatch::kTogether;
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        IonBatch ions;
        Peaks peaks;
        std::vector<double> y;
        std::vector<int> order;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t g = 0; g < n_groups; ++g) {
            const int64_t first = g * IonBatch::kTogether, last = std::min(b.n, first + IonBatch::kTogether);
            ions.predict(b, first, last, models, fold, masses, lo, hi);
            for (int64_t i = first; i < last; ++i) {
                const IonBatch::Range& r = ions.range[static_cast<size_t>(i - first)];
                float* o = out + i * kMeasures;
                std::fill(o, o + kMeasures, 0.0f);
                if (r.n == 0) continue;
                IonBatch::Ions& e = ions.of_model[static_cast<size_t>(fold[i])];
                peaks.load(run, b.spec[i], claimed);
                y.clear();
                for (int k = 0; k < r.n; ++k) y.push_back(static_cast<double>(peaks.strongest(e.ion[r.first + static_cast<size_t>(k)].at, tol)));
                measure(e.f.data() + r.first, y.data(), e.ion.data() + r.first, r.n, peaks.current(), order, o);
            }
        }
    }
}

// An ion as one number: 10000 * type (0 = b, 1 = y) + 1000 * charge + residues. Zero means none.
inline int32_t ion_code(const Ion& ion) noexcept { return ion.type * 10000 + ion.charge * 1000 + ion.number; }

// The `top` strongest ions that the models predict for every peptide, strongest first, with their share of all ions.
inline void predict_strongest(const MatchBatch& b, const std::vector<Model>& models, const int32_t* fold, const ResidueMasses& masses, double lo, double hi,
                              int top, float* share, int32_t* code, [[maybe_unused]] int n_threads) {
    const int64_t n_groups = (b.n + IonBatch::kTogether - 1) / IonBatch::kTogether;
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        IonBatch ions;
        std::vector<int> order;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (int64_t g = 0; g < n_groups; ++g) {
            const int64_t first = g * IonBatch::kTogether, last = std::min(b.n, first + IonBatch::kTogether);
            ions.predict(b, first, last, models, fold, masses, lo, hi, false);
            for (int64_t i = first; i < last; ++i) {
                float* s = share + i * top;
                int32_t* c = code + i * top;
                std::fill(s, s + top, 0.0f); std::fill(c, c + top, 0);
                const IonBatch::Range& r = ions.range[static_cast<size_t>(i - first)];
                const IonBatch::Ions& e = ions.of_model[static_cast<size_t>(fold[i])];
                const Ion* ion = e.ion.data() + r.first;
                order.clear();
                if (!e.prob.empty()) {
                    const float* pr = e.prob.data() + r.first;
                    double sum = 0.0;
                    for (int k = 0; k < r.n; ++k) if (ion[k].loss == 0) { order.push_back(k); sum += static_cast<double>(pr[k]); }
                    const int keep = std::min(top, static_cast<int>(order.size()));
                    std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int u, int v) { return pr[u] != pr[v] ? pr[u] > pr[v] : u < v; });
                    const double inv_s = 1.0 / std::max(1e-30, sum);
                    for (int k = 0; k < keep; ++k) {
                        const int u = order[static_cast<size_t>(k)];
                        s[k] = static_cast<float>(static_cast<double>(pr[u]) * inv_s);
                        c[k] = ion_code(ion[u]);
                    }
                } else {
                    const double* f = e.f.data() + r.first;
                    double highest = -std::numeric_limits<double>::infinity(), sum = 0.0;
                    for (int k = 0; k < r.n; ++k) if (ion[k].loss == 0) { order.push_back(k); highest = std::max(highest, f[k]); }
                    for (int k : order) sum += std::exp(f[k] - highest);
                    const int keep = std::min(top, static_cast<int>(order.size()));
                    std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int u, int v) { return f[u] != f[v] ? f[u] > f[v] : u < v; });
                    for (int k = 0; k < keep; ++k) {
                        const int u = order[static_cast<size_t>(k)];
                        s[k] = static_cast<float>(std::exp(f[u] - highest) / sum);
                        c[k] = ion_code(ion[u]);
                    }
                }
            }
        }
    }
}

// m/z of the coded ions of every peptide, `top` codes each; zero where there is none.
inline void ions_of_codes(const MatchBatch& b, const ResidueMasses& masses, const int32_t* code, int top, double* mz, [[maybe_unused]] int n_threads) {
#ifdef _OPENMP
    #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(static)
#endif
    for (int64_t i = 0; i < b.n; ++i) {
        Peptide p;
        const bool ok = p.load(b, i, masses);
        for (int k = 0; k < top; ++k) {
            const int32_t v = code[i * top + k];
            const int number = v % 1000, z = (v / 1000) % 10, type = v / 10000;
            double& o = mz[i * top + k];
            o = 0.0;
            if (v <= 0 || !ok || number < 1 || number >= p.length || z < 1 || (type != 0 && type != 1)) continue;
            const double neutral = type == 0 ? p.prefix[static_cast<size_t>(number - 1)] : p.total - p.prefix[static_cast<size_t>(p.length - number - 1)] + MASS_H2O;
            o = (neutral + z * MASS_PROTON) / z;
        }
    }
}

} // namespace spectrum_model
} // namespace cupella

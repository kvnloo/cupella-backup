#pragma once
// First stage of the fragment search: a rough score for every candidate of every query.
//
// Candidates lie sorted by mass. They are cut into tiles, and a tile holds the b and y ions of its candidates sorted by
// m/z. One sweep over the peaks of a spectrum then finds every ion of the tile that a peak explains. The work grows
// with the number of matches, not with the number of theoretical ions, and a tile is built once for all queries.
//
// The rough score is the full score (dda_core.hpp) except that the costs of ions without a peak, the chance signal and
// its variance enter as averages over the spectrum, and that neutral losses are left out. The candidates with the
// best rough scores go on to the full score. All sums are integers, so that nothing depends on threads or tiles.
#include "chemistry.hpp"
#include "fragment_peaks.hpp"
#include "mzml_reader.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && !defined(__SANITIZE_ADDRESS__)
#define CUPELLA_TILE_CLONES __attribute__((target_clones("default", "avx2", "avx512f"), noinline))
#else
#define CUPELLA_TILE_CLONES
#endif

namespace cupella {

// One precursor hypothesis to be searched against one fragment spectrum.
struct DdaQuery {
    int32_t spec_idx = -1;
    int32_t charge = 0;         // 0 = unknown
    double  precursor_mz = 0.0;
};

struct SearchSettings {
    FragmentTolerance fragment;
    double fragment_sigma_ppm = 0.0;    // spread of fragment mass errors; both 0: they carry no evidence
    double fragment_sigma_da = 0.0;
    double precursor_tol_ppm = 20.0;
    double precursor_shift_ppm = 0.0;
    double precursor_sigma_ppm = 0.0;   // 0: precursor mass errors carry no evidence
    int min_isotope = -1, max_isotope = 2;
    int min_charge = 2, max_charge = 4;
    std::array<double, 4> isotope_log_prior{};      // of the isotope offsets -1, 0, 1, 2
    bool phospho_losses = false;

    inline std::pair<int, int> charges(int known) const noexcept {
        if (known == 1 && min_charge == 1) return {1, 1};
        if (known >= min_charge && known <= std::max(max_charge, 6)) return {known, known};
        return {min_charge, max_charge};
    }
    inline double isotope_prior(int offset) const noexcept { return offset >= -1 && offset <= 2 ? isotope_log_prior[static_cast<size_t>(offset + 1)] : 0.0; }
};

// The best candidates of every query by rough score, and number, mean and spread of the rough scores of all of them.
class RoughScores {
public:
    static constexpr size_t kBest = 16;         // candidates per query that get the full score

    struct Candidate {
        float score = 0.0f;
        int32_t peptidoform = -1;
        int32_t seq_idx = -1;
        uint64_t tie_hash = 0;
        int8_t charge = 0;
        int8_t isotope = 0;
        inline bool operator<(const Candidate& o) const noexcept {      // the better one first (strictly label-free tie-break)
            if (score != o.score) return score > o.score;
            if (tie_hash != o.tie_hash) return tie_hash < o.tie_hash;
            if (charge != o.charge) return charge < o.charge;
            if (isotope != o.isotope) return isotope < o.isotope;
            return peptidoform < o.peptidoform;
        }
    };
    static inline uint64_t label_free_hash(const DigestDB& db, int32_t pf, int8_t charge, int8_t isotope) noexcept {
        const auto& p = db.peptidoform(static_cast<size_t>(pf));
        const std::string_view sv = db.seq_view(p.seq_idx);
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : sv) { h ^= c; h *= 1099511628211ULL; }
        uint64_t mix = (static_cast<uint64_t>(static_cast<uint8_t>(p.mod_pos[0])) << 48) ^ (static_cast<uint64_t>(static_cast<uint8_t>(p.mod_pos[1])) << 40) ^ (static_cast<uint64_t>(p.mod_type[0]) << 32) ^ (static_cast<uint64_t>(p.mod_type[1]) << 24) ^ (static_cast<uint64_t>(p.n_mods) << 16) ^ (static_cast<uint64_t>(static_cast<uint8_t>(charge)) << 8) ^ static_cast<uint64_t>(static_cast<uint8_t>(isotope));
        h ^= mix; h *= 1099511628211ULL;
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27; h *= 0x94d049bb133111ebULL;
        return h ^ (h >> 31);
    }
    static inline void keep_distinct_sequences(std::vector<Candidate>& v) {
        std::sort(v.begin(), v.end());
        size_t w = 0;
        for (size_t i = 0; i < v.size() && w < kBest; ++i) {
            bool dup = false;
            for (size_t j = 0; j < w; ++j) {
                if (v[j].seq_idx == v[i].seq_idx) { dup = true; break; }
            }
            if (!dup) v[w++] = v[i];
        }
        v.erase(v.begin() + static_cast<std::ptrdiff_t>(w), v.end());
    }
    struct Total {                              // scores in units of 2^-8, so that sums do not depend on their order
        int64_t n = 0, sum = 0, square = 0;
        static constexpr double kUnit = 256.0;
        inline double mean() const noexcept { return n > 0 ? static_cast<double>(sum) / static_cast<double>(n) / kUnit : 0.0; }
        inline double sd() const noexcept {
            const double k = static_cast<double>(n), m = static_cast<double>(sum) / std::max(1.0, k);
            return n > 1 ? std::sqrt(std::max(0.0, (static_cast<double>(square) - k * m * m) / (k - 1.0))) / kUnit : 0.0;
        }
    };

    RoughScores(const RoughScores&) = delete;
    RoughScores(RoughScores&&) = default;
    explicit RoughScores(int64_t n_queries) : best_(static_cast<size_t>(n_queries) * kBest), count_(static_cast<size_t>(n_queries)), total_(static_cast<size_t>(n_queries)), lock_(static_cast<size_t>(n_queries)) {}

    inline int64_t size() const noexcept { return static_cast<int64_t>(count_.size()); }
    inline const Candidate* begin(int64_t q) const noexcept { return best_.data() + static_cast<size_t>(q) * kBest; }
    inline const Candidate* end(int64_t q) const noexcept { return begin(q) + count_[static_cast<size_t>(q)]; }
    inline bool empty(int64_t q) const noexcept { return count_[static_cast<size_t>(q)] == 0; }
    inline const Total& total(int64_t q) const noexcept { return total_[static_cast<size_t>(q)]; }

    // Candidates below this score cannot be among the best any more.
    float bar(int64_t q) noexcept {
        const Guard guard(lock_[static_cast<size_t>(q)]);
        return count_[static_cast<size_t>(q)] < kBest ? -std::numeric_limits<float>::infinity() : begin(q)[kBest - 1].score;
    }
    // Adds what one tile has found for a query. The order of the calls does not matter.
    void add(int64_t q, std::vector<Candidate>& found, const Total& more) {
        const size_t u = static_cast<size_t>(q);
        const Guard guard(lock_[u]);
        total_[u].n += more.n; total_[u].sum += more.sum; total_[u].square += more.square;
        if (found.empty()) return;
        found.reserve(found.size() + count_[u]);
        for (const Candidate* c = begin(q); c != end(q); ++c) found.push_back(*c);
        keep_distinct_sequences(found);
        const size_t n = found.size();
        std::copy_n(found.begin(), n, best_.begin() + static_cast<std::ptrdiff_t>(u * kBest));
        count_[u] = static_cast<uint32_t>(n);
    }
    // Saves the full score where nothing can come of it: a query whose best candidate scores below the median of the
    // queries that a decoy wins. Targets and decoys are treated alike.
    void drop_below_typical_decoy(const DigestDB& db) {
        const int64_t n_pf = static_cast<int64_t>(db.forms.size());
        std::vector<float> decoys;
        for (int64_t q = 0; q < size(); ++q) {
            for (const Candidate* c = begin(q); c != end(q); ++c) {
                if (c->peptidoform < 0 || c->peptidoform >= n_pf) {
                    throw std::out_of_range("drop_below_typical_decoy: candidate peptidoform index outside database");
                }
            }
            if (!empty(q) && db.peptidoform(static_cast<size_t>(begin(q)->peptidoform)).decoy_rank > 0) decoys.push_back(begin(q)->score);
        }
        if (decoys.empty()) return;
        const auto middle = decoys.begin() + static_cast<std::ptrdiff_t>(decoys.size() / 2);
        std::nth_element(decoys.begin(), middle, decoys.end());
        for (int64_t q = 0; q < size(); ++q) if (!empty(q) && begin(q)->score < *middle) count_[static_cast<size_t>(q)] = 0;
    }

private:
    struct Guard {
        std::atomic_flag& flag;
        explicit Guard(std::atomic_flag& f) noexcept : flag(f) { while (flag.test_and_set(std::memory_order_acquire)) {} }
        ~Guard() { flag.clear(std::memory_order_release); }
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;
    };
    std::vector<Candidate> best_;               // kBest per query, the better one first
    std::vector<uint32_t> count_;
    std::vector<Total> total_;
    std::vector<std::atomic_flag> lock_;
};

namespace tiles {

constexpr double kFixed = 262144.0;              // m/z in units of 2^-18 Da
constexpr int kBucketShift = 14;                 // buckets of 1/16 Da
constexpr double kNat = 1024.0;                  // evidence in units of 2^-10
constexpr double kSignal = 32768.0;              // signal in units of 2^-15
constexpr double kCurrent = 1048576.0;           // current in units of 2^-20
constexpr int64_t kSpectraAtOnce = 65536;        // limits the memory that peaks take
constexpr int kMassSteps = 256;                  // table of the evidence of a mass error over the tolerance
constexpr uint32_t kB = 0, kY = 1, kOther = 2;   // ions that count as b, as y, or only as signal

// Sums of these wrap around, so a negative mass shift needs no care.
inline uint32_t fixed(double mz) noexcept { return static_cast<uint32_t>(static_cast<int64_t>(mz * kFixed + 0.5)); }

// Natural logarithm of a positive finite number, within 1e-4.
inline float quick_log(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const float exponent = static_cast<float>(static_cast<int32_t>(bits >> 23) - 127);
    const float t = std::bit_cast<float>((bits & 0x007FFFFFU) | 0x3F800000U) - 1.0f;
    return exponent * 0.69314718f + t * (0.99744897f + t * (-0.47130129f + t * (0.22568571f - 0.05875714f * t)));
}

struct Peak {
    uint32_t lo = 0, hi = 0;            // ions in this range belong to this peak; ranges of different peaks are disjoint
    uint32_t centre = 0;
    uint32_t steps = 0;                 // steps of the mass-error table per unit of distance, times 2^32
    int32_t current = 0;                // zero, like the evidence, for a peak that does not stand out from the noise
    int16_t evidence = 0;
    uint16_t signal = 0;
};

// One fragment spectrum with its queries.
struct Spectrum {
    int64_t first_query = 0, last_query = 0;
    int64_t first_peak = 0;
    int32_t n_peaks = 0, thread = 0;
    float miss = 0.0f;                  // average cost of an ion without peak
    float background = 0.0f, variance = 1.0f;       // average chance signal per ion
};

struct Window {                         // candidates of one query at one charge and isotope offset
    double mass = 0.0;
    int32_t spectrum = -1, query = -1;
    int32_t first = 0, last = 0;
    float prior = 0.0f;
    int8_t charge = 0, isotope = 0;
};

struct Sum {                            // what the peaks add up to for one candidate
    int32_t evidence = 0, signal = 0, current = 0;
    uint32_t hits = 0;                  // b ions + 65536 * y ions
};

struct Masses {
    std::array<uint32_t, 128> residue{};
    std::array<uint32_t, 256> modification{};
    uint32_t nterm = 0, proton = 0, phosphoric = 0;
    double last_residue = 0.0;          // what y1 has beyond its residue
    explicit Masses(const DigestDB& db) {
        for (size_t c = 0; c < residue.size(); ++c) residue[c] = fixed(db.aa_table[c]);
        for (size_t m = 1; m < modification.size(); ++m) modification[m] = fixed(db.var_mod_mass[m]);
        nterm = fixed(db.static_nterm_mass); proton = fixed(MASS_PROTON); phosphoric = fixed(MASS_H3PO4);
        last_residue = db.static_cterm_mass + MASS_H2O + MASS_PROTON;
    }
};

// Singly charged b and y ions of a run of candidates, sorted by m/z into buckets. An ion takes four bytes: its place in
// the bucket with its kind, and its candidate. Offsets take two bytes as long as they fit, so a tile stays in the cache.
struct Tile {
    struct Ion { uint16_t place, candidate; };
    int64_t first = 0, last = 0;
    std::vector<uint8_t> length;        // of every candidate
    int shortest = 0, longest = 0;

    void build(const DigestDB& db, const Masses& masses, int64_t from, int64_t to, bool phospho_losses) {
        first = from; last = to;
        mz_.clear(); of_.clear();
        length.resize(static_cast<size_t>(to - from));
        uint32_t highest = 0;
        shortest = 255; longest = 0;
        for (int64_t i = from; i < to; ++i) {
            const auto& f = db.forms[static_cast<size_t>(i)];
            const auto text = db.seq_view(db.sequence(f));
            const char* seq = text.data();
            const uint8_t size = static_cast<uint8_t>(std::min<size_t>(255, text.size()));
            const int n = size;
            const int n_mods = f.count();
            length[static_cast<size_t>(i - from)] = size;
            shortest = std::min(shortest, n); longest = std::max(longest, n);
            if (n < 3) continue;
            const uint32_t id = static_cast<uint32_t>(i - from) << 2;
            const uint32_t total = fixed(db.sorted_masses[static_cast<size_t>(i)] + MASS_PROTON);
            highest = std::max(highest, total);
            int phosphates = 0;
            if (phospho_losses) {
                for (int j = 0; j < n_mods; ++j) {
                    const int p = f.mod_pos[j];
                    if (mod_kind(f.mod_type[j]) == 2 && p >= 0 && p < n && (seq[p] == 'S' || seq[p] == 'T')) ++phosphates;
                }
            }
            const bool losses = phosphates > 0;
            const size_t start = mz_.size();
            mz_.resize(start + static_cast<size_t>(losses ? 4 * n : 2 * n));
            of_.resize(mz_.size());
            uint32_t *at = mz_.data() + start, *of = of_.data() + start;
            const auto add = [&](uint32_t where, uint32_t kind) { *at++ = where; *of++ = id | kind; };
            uint32_t prefix = masses.nterm;
            int phospho = 0;
            for (int k = 0; k + 1 < n; ++k) {
                prefix += masses.residue[static_cast<unsigned char>(seq[k])];
                for (int m = 0; m < n_mods; ++m) {
                    if (f.mod_pos[m] != k) continue;
                    prefix += masses.modification[f.mod_type[m]];
                    phospho += mod_kind(f.mod_type[m]) == 2 && (seq[k] == 'S' || seq[k] == 'T');
                }
                if (k >= 1) {
                    add(prefix + masses.proton, kB);
                    if (losses && phospho > 0) add(prefix + masses.proton - masses.phosphoric, kOther);
                }
                if (k + 2 < n) {
                    add(total - prefix, kY);
                    if (losses && phosphates > phospho) add(total - prefix - masses.phosphoric, kOther);
                }
            }
            uint32_t y1 = fixed(db.aa_table[static_cast<unsigned char>(seq[n - 1])] + masses.last_residue);
            for (int m = 0; m < n_mods; ++m) if (f.mod_pos[m] == n - 1) y1 += masses.modification[f.mod_type[m]];
            add(y1, kOther);
            mz_.resize(static_cast<size_t>(at - mz_.data()));
            of_.resize(mz_.size());
        }
        n_buckets_ = (highest >> kBucketShift) + 2;
        for (uint32_t& at : mz_) if ((at >> kBucketShift) >= n_buckets_) at = highest;      // a loss below zero; no peak lies there
        ion_.resize(mz_.size());
        if (mz_.size() < 65536) sort(offset16_); else sort(offset32_);
    }

    // Adds every ion that a peak explains. Fragments of charge 2 are looked up at the m/z of their singly charged form.
    template <int Charge>
    void sweep(const Peak* peak, int n, const std::array<int32_t, kMassSteps + 1>& mass_evidence, uint32_t proton, Sum* sum) const noexcept {
        if (mz_.size() < 65536) sweep_with<Charge>(offset16_.data(), peak, n, mass_evidence, proton, sum);
        else sweep_with<Charge>(offset32_.data(), peak, n, mass_evidence, proton, sum);
    }

private:
    // Counting sort. offset[b] is the first ion of bucket b; while ions are placed, offset[b + 1] is the next free place of b.
    template <class Offset>
    void sort(std::vector<Offset>& offset) {
        offset.assign(static_cast<size_t>(n_buckets_) + 2, 0);
        for (uint32_t at : mz_) ++offset[(at >> kBucketShift) + 2];
        for (size_t b = 3; b < offset.size(); ++b) offset[b] = static_cast<Offset>(offset[b] + offset[b - 1]);
        for (size_t e = 0; e < mz_.size(); ++e) {
            const uint32_t at = mz_[e], place = at & ((1U << kBucketShift) - 1U);
            ion_[offset[(at >> kBucketShift) + 1]++] = {static_cast<uint16_t>(place << 2 | (of_[e] & 3U)), static_cast<uint16_t>(of_[e] >> 2)};
        }
    }

    template <int Charge, class Offset>
    void sweep_with(const Offset* offset, const Peak* peak, int n, const std::array<int32_t, kMassSteps + 1>& mass_evidence, uint32_t proton, Sum* sum) const noexcept {
        const Ion* ion = ion_.data();
        for (const Peak* const end = peak + n; peak != end; ++peak) {
            const uint32_t lo = Charge == 1 ? peak->lo : 2 * peak->lo - proton, hi = Charge == 1 ? peak->hi : 2 * peak->hi - proton;
            const uint32_t centre = Charge == 1 ? peak->centre : 2 * peak->centre - proton, width = hi - lo;
            const uint32_t last_bucket = std::min(hi >> kBucketShift, n_buckets_ - 1);
            if ((lo >> kBucketShift) >= n_buckets_) break;
            const int32_t signal = Charge == 1 ? peak->signal : peak->signal - peak->signal / 4, kept = peak->evidence > 0 ? -1 : 0;
            const std::array<uint32_t, 4> hit{static_cast<uint32_t>(kept) & 1U, static_cast<uint32_t>(kept) & 65536U, 0U, 0U};
            for (uint32_t b = lo >> kBucketShift; b <= last_bucket; ++b) {
                const uint32_t base = b << kBucketShift;
                for (uint32_t e = offset[b], stop = offset[b + 1]; e < stop; ++e) {
                    // No branch: whether an ion lies inside the range cannot be predicted.
                    const uint32_t at = base + (ion[e].place >> 2), kind = ion[e].place & 3U;
                    const int32_t in = -static_cast<int32_t>(at - lo <= width && (Charge == 1 || kind != kOther));
                    const uint64_t distance = at > centre ? at - centre : centre - at;
                    const uint64_t step = std::min<uint64_t>((distance * peak->steps) >> (31 + Charge), kMassSteps);
                    Sum& s = sum[ion[e].candidate];
                    s.evidence += (peak->evidence + (mass_evidence[static_cast<size_t>(step)] & kept)) & in;
                    s.signal += signal & in;
                    s.current += peak->current & in;
                    s.hits += hit[kind] & static_cast<uint32_t>(in);
                }
            }
        }
    }

    uint32_t n_buckets_ = 0;
    std::vector<Ion> ion_;
    std::vector<uint16_t> offset16_;
    std::vector<uint32_t> offset32_;
    std::vector<uint32_t> mz_, of_;     // before sorting
};

// Turns the peaks of a spectrum into disjoint ranges: where two peaks compete for an ion, the stronger one has it.
inline void rough_peaks(const CleanPeaks& c, const SearchSettings& set, std::vector<Peak>& out, Spectrum& spectrum) {
    const int n = static_cast<int>(c.mz.size());
    const double unshift = 1.0 / (1.0 + set.fragment.shift_ppm * 1e-6);
    const auto left = [&](int i) { const double m = c.mz[static_cast<size_t>(i)]; return m - set.fragment.half_width(m); };
    const auto right = [&](int i) { const double m = c.mz[static_cast<size_t>(i)]; return m + set.fragment.half_width(m); };
    const auto stronger = [&](int i, int j) { const float a = c.intensity[static_cast<size_t>(i)], b = c.intensity[static_cast<size_t>(j)]; return a != b ? a > b : i < j; };
    const auto to_q = [&](double obs_mz) noexcept -> int64_t {
        const double v = (obs_mz - set.fragment.shift_da) * unshift;
        if (!(v > -1e9 && v < 1e9)) return v >= 0.0 ? (INT64_C(1) << 50) : -(INT64_C(1) << 50);
        return static_cast<int64_t>(std::floor(v * kFixed + 0.5));
    };
    std::vector<int64_t> qlo(static_cast<size_t>(n)), qhi(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        qlo[static_cast<size_t>(i)] = to_q(left(i));
        qhi[static_cast<size_t>(i)] = to_q(right(i));
    }
    const int64_t q_min = static_cast<int64_t>(kFixed);          // > 1.0 Da in unshifted coords
    const int64_t q_max = static_cast<int64_t>(8000.0 * kFixed); // < 8000.0 Da (prevents uint32 wrap at z >= 2)
    const size_t before = out.size();
    for (int i = 0; i < n; ++i) {
        const double m = c.mz[static_cast<size_t>(i)], half = set.fragment.half_width(m);
        if (!std::isfinite(m) || !(half > 0.0)) continue;
        // Clip directly in quantized unshifted fixed-point units so surviving intervals are strictly disjoint even under shift_ppm > 0.
        int64_t lo = qlo[static_cast<size_t>(i)], hi = qhi[static_cast<size_t>(i)];
        for (int j = i - 1; j >= 0 && qhi[static_cast<size_t>(j)] >= qlo[static_cast<size_t>(i)]; --j)
            if (stronger(j, i)) lo = std::max(lo, qhi[static_cast<size_t>(j)] + 1);
        for (int j = i + 1; j < n && qlo[static_cast<size_t>(j)] <= qhi[static_cast<size_t>(i)]; ++j)
            if (stronger(j, i)) hi = std::min(hi, qlo[static_cast<size_t>(j)] - 1);
        const int64_t qm = to_q(m);
        if (hi < lo || !(lo > q_min) || !(hi < q_max) || !(qm > 0) || !(qm < q_max)) continue;
        Peak p;
        p.lo = static_cast<uint32_t>(lo);
        p.hi = static_cast<uint32_t>(hi);
        p.centre = static_cast<uint32_t>(qm);
        p.signal = static_cast<uint16_t>(static_cast<double>(c.relative[static_cast<size_t>(i)]) * kSignal + 0.5);
        if (c.kept[static_cast<size_t>(i)] != 0) {
            const double v = static_cast<double>(c.intensity[static_cast<size_t>(i)]);
            const double expected = 2.0 * half * c.density[static_cast<size_t>(CleanPeaks::bin(m))];
            const double chance = std::max(1e-9, expected < 0.1 ? expected * (1.0 - expected * (0.5 - expected / 6.0)) : c.chance(CleanPeaks::bin(m), half));
            p.evidence = static_cast<int16_t>(std::max(1.0, -0.30 * kNat * static_cast<double>(quick_log(static_cast<float>(chance))) * c.weight(v) + 0.5));
            p.current = std::max(1, static_cast<int32_t>(v / c.strongest * kCurrent + 0.5));
            p.steps = static_cast<uint32_t>(std::min(4294967295.0, 4294967296.0 * kMassSteps / (half * kFixed)));
        }
        out.push_back(p);
    }
    spectrum.n_peaks = static_cast<int32_t>(out.size() - before);

    std::array<double, CleanPeaks::kBins> signal{}, square{};
    for (int i = 0; i < n; ++i) {
        const double y = static_cast<double>(c.relative[static_cast<size_t>(i)]);
        const size_t b = static_cast<size_t>(CleanPeaks::bin(c.mz[static_cast<size_t>(i)]));
        signal[b] += y;
        square[b] += y * y;
    }
    double miss = 0.0, background = 0.0, variance = 0.0;
    const int b0 = CleanPeaks::bin(c.mz.front()), b1 = CleanPeaks::bin(c.mz.back());
    for (int b = b0; b <= b1; ++b) {
        const double half = set.fragment.half_width((b + 0.5) * CleanPeaks::kBinWidth), chance = c.chance(b, half);
        const double share = std::min(1.0, 2.0 * half / CleanPeaks::kBinWidth), y = share * signal[static_cast<size_t>(b)];
        miss -= std::log(chance) * chance * c.mean_weight[static_cast<size_t>(b)];
        background += y;
        variance += std::max(1e-6, share * square[static_cast<size_t>(b)] - y * y);
    }
    const double bins = b1 - b0 + 1;
    spectrum.miss = static_cast<float>(0.30 * miss / bins);
    spectrum.background = static_cast<float>(background / bins);
    spectrum.variance = static_cast<float>(variance / bins);
}

// What the rough score takes from the length of a peptide alone, for one spectrum. Ions of charge 2 count 0.75 in the
// signal, as in the full score.
struct LengthTerms {
    struct Term { float missed = 0.0f, background = 0.0f, variance = 1.0f, log_variance = 0.0f, below = 1.0f; };
    std::array<Term, 256> of{};
    void set(const Spectrum& s, int shortest, int longest, bool charge_two) noexcept {
        for (int n = std::max(3, shortest); n <= longest; ++n) {
            const float one = static_cast<float>(2 * n - 3), two = charge_two ? static_cast<float>(2 * n - 4) : 0.0f;
            const float variance = s.variance * (one + 0.5625f * two);
            of[static_cast<size_t>(n)] = {s.miss * (one + two), s.background * (one + 0.75f * two), variance, quick_log(variance), 1.0f / std::sqrt(std::max(1.0f, variance))};
        }
    }
};

constexpr size_t kBatch = 64;
constexpr float kNever = -1e30f;                 // the score of a candidate without a matched b or y ion

// Rough scores of up to kBatch candidates in a row, and the same in units of the totals. The arithmetic runs over whole
// arrays and has no branches.
CUPELLA_TILE_CLONES inline void score_batch(const Sum* __restrict sum, const uint8_t* __restrict length, const double* __restrict mass, size_t n, double target, float per_ppm, float prior,
                                            const LengthTerms::Term* __restrict terms, const float* __restrict log_factorial, float* __restrict rank, int32_t* __restrict units) noexcept {
    std::array<float, kBatch> z{}, evidence{}, above{}, under{}, current{}, factorial{}, variance, log_variance{}, below{}, hit{};
    variance.fill(1.0f);
    for (size_t k = 0; k < n; ++k) {
        const Sum& s = sum[k];
        const LengthTerms::Term& t = terms[length[k]];
        const float signal = static_cast<float>(s.signal) * static_cast<float>(1.0 / kSignal) - t.background;
        z[k] = static_cast<float>(target - mass[k]) * per_ppm;
        evidence[k] = static_cast<float>(s.evidence) * static_cast<float>(1.0 / kNat) - t.missed;
        above[k] = std::max(signal, 0.0f);
        under[k] = std::min(signal, 0.0f);
        current[k] = static_cast<float>(s.current) * static_cast<float>(100.0 / kCurrent);
        factorial[k] = log_factorial[s.hits & 255U] + log_factorial[(s.hits >> 16) & 255U];
        variance[k] = t.variance; log_variance[k] = t.log_variance; below[k] = t.below;
        hit[k] = s.hits != 0 ? 1.0f : 0.0f;
    }
    for (size_t k = 0; k < kBatch; ++k) {
        // Bennett bound of a signal above its expectation, in standard deviations below it.
        const float all = variance[k] + above[k], surprise = all * (quick_log(all) - log_variance[k]) - above[k] + under[k] * below[k];
        const float matched = hit[k] * (factorial[k] + quick_log(current[k] + (1.0f - hit[k])));
        const float score = prior - 2.5f * quick_log(1.0f + 0.25f * z[k] * z[k]) + evidence[k] + 0.35f * surprise + 0.5f * matched;
        rank[k] = hit[k] * score + (1.0f - hit[k]) * kNever;
        units[k] = static_cast<int32_t>(score * static_cast<float>(RoughScores::Total::kUnit));
    }
}

struct Batch {
    std::array<float, kBatch> rank{};
    RoughScores::Total total;

    void run(const Sum* sum, const uint8_t* length, const double* mass, size_t n, double target, float per_ppm, float prior, const LengthTerms& terms) noexcept {
        static const std::array<float, 256> log_factorial = [] { std::array<float, 256> t{}; for (int k = 1; k < 256; ++k) t[static_cast<size_t>(k)] = static_cast<float>(std::lgamma(k + 1.0)); return t; }();
        std::array<int32_t, kBatch> units;
        score_batch(sum, length, mass, n, target, per_ppm, prior, terms.of.data(), log_factorial.data(), rank.data(), units.data());
        total.n += static_cast<int64_t>(n);
        for (size_t k = 0; k < n; ++k) { total.sum += units[k]; total.square += static_cast<int64_t>(units[k]) * units[k]; }
    }
};

struct Block {
    const DdaQuery* query = nullptr;
    std::vector<Spectrum> spectra;
    std::vector<std::vector<Peak>> peaks;       // by the thread that prepared them
    std::vector<Window> windows;                // by spectrum
};

// Peaks of every spectrum and candidates of every query.
inline void prepare(const SpectraRun& run, const DigestDB& db, const uint8_t* claimed, const SearchSettings& set, Block& block, int team) {
    std::vector<std::vector<Window>> found(block.spectra.size());
    block.peaks.assign(static_cast<size_t>(team), {});
#ifdef _OPENMP
    #pragma omp parallel num_threads(team)
#endif
    {
#ifdef _OPENMP
        const int me = omp_get_thread_num();
#else
        const int me = 0;
#endif
        CleanPeaks clean;
        std::vector<Interval> traces;
        std::vector<Peak>& peaks = block.peaks[static_cast<size_t>(me)];
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 32)
#endif
        for (int64_t g = 0; g < static_cast<int64_t>(block.spectra.size()); ++g) {
            Spectrum& s = block.spectra[static_cast<size_t>(g)];
            traces.clear();
            for (int64_t q = s.first_query; q < s.last_query; ++q) add_precursor_traces(block.query[q].precursor_mz, block.query[q].charge, set.phospho_losses, set.fragment, traces);
            s.thread = me;
            s.first_peak = static_cast<int64_t>(peaks.size());
            if (!clean.load(run, block.query[s.first_query].spec_idx, claimed, traces, set.fragment)) continue;
            rough_peaks(clean, set, peaks, s);
            for (int64_t q = s.first_query; q < s.last_query; ++q) {
                const double mz = block.query[q].precursor_mz;
                if (!(mz > 100.0)) continue;
                const double true_mz = mz / (1.0 + set.precursor_shift_ppm * 1e-6);
                const auto [z0, z1] = set.charges(block.query[q].charge);
                for (int z = z0; z <= z1; ++z) {
                    const double half = std::max(0.002, mz * set.precursor_tol_ppm * 1e-6 * z);
                    for (int iso = set.min_isotope; iso <= set.max_isotope; ++iso) {
                        const double mass = (true_mz - MASS_PROTON) * z - iso * MASS_C13_DIFF;
                        if (mass < 400.0) continue;
                        const auto [first, last] = db.mass_range(mass - half, mass + half);
                        if (first >= last) continue;
                        found[static_cast<size_t>(g)].push_back({mass, static_cast<int32_t>(g), static_cast<int32_t>(q), static_cast<int32_t>(first), static_cast<int32_t>(last),
                                                                 static_cast<float>(set.isotope_prior(iso)), static_cast<int8_t>(z), static_cast<int8_t>(iso)});
                    }
                }
            }
        }
    }
    block.windows.clear();
    for (auto& f : found) { block.windows.insert(block.windows.end(), f.begin(), f.end()); std::vector<Window>().swap(f); }
}

} // namespace tiles

// Rough scores of all candidates of all queries. Queries of the same spectrum must follow each other; what their
// precursors leave in the spectrum is hidden from all of them.
inline RoughScores rough_search(const SpectraRun& run, const DigestDB& db, const DdaQuery* query, int64_t n_queries, const uint8_t* claimed, const SearchSettings& set, [[maybe_unused]] int n_threads) {
    using namespace tiles;
    RoughScores out(n_queries);
    const int64_t n_candidates = static_cast<int64_t>(db.sorted_masses.size());
#ifdef _OPENMP
    const int team = std::max(1, n_threads > 0 ? n_threads : omp_get_max_threads());
#else
    const int team = 1;
#endif
    const Masses masses(db);
    // Evidence of a mass error: Student-t around zero against a uniform error, limited to +-2.5 nats.
    std::array<int32_t, kMassSteps + 1> mass_evidence{};
    if (set.fragment_sigma_ppm > 0.0 || set.fragment_sigma_da > 0.0) {
        const double sigma = std::max(0.1, set.fragment.ppm > 0.0 ? set.fragment_sigma_ppm / set.fragment.ppm : set.fragment_sigma_da / std::max(1e-9, set.fragment.da));
        for (int k = 0; k <= kMassSteps; ++k) {
            const double z = (std::min(k, kMassSteps - 1) + 0.5) / kMassSteps / sigma;
            mass_evidence[static_cast<size_t>(k)] = static_cast<int32_t>(std::lround(0.35 * kNat * std::clamp(std::log(0.7978845608028654 / sigma) - 2.5 * std::log1p(0.25 * z * z), -2.5, 2.5)));
        }
    }
    const float inverse_sigma = set.precursor_sigma_ppm > 0.0 ? static_cast<float>(1.0 / std::max(0.8, set.precursor_sigma_ppm)) : 0.0f;

    Block block;
    block.query = query;
    for (int64_t next = 0; next < n_queries;) {
        block.spectra.clear();
        for (; next < n_queries; ++next) {
            if (block.spectra.empty() || query[next].spec_idx != query[next - 1].spec_idx) {
                if (static_cast<int64_t>(block.spectra.size()) == kSpectraAtOnce) break;
                block.spectra.emplace_back();
                block.spectra.back().first_query = next;
            }
            block.spectra.back().last_query = next + 1;
        }
        prepare(run, db, claimed, set, block, team);
        const std::vector<Window>& windows = block.windows;
        if (windows.empty()) continue;

        // A tile holds about as many candidates as a window. jobs: the windows that reach into each tile.
        int64_t covered = 0;
        for (const Window& w : windows) covered += w.last - w.first;
        const int64_t size = static_cast<int64_t>(std::bit_ceil(static_cast<uint64_t>(std::clamp<int64_t>(covered / static_cast<int64_t>(windows.size()), 256, 8192))));
        const int64_t n_tiles = (n_candidates + size - 1) / size;
        std::vector<int64_t> first_job(static_cast<size_t>(n_tiles) + 1, 0);
        for (const Window& w : windows) for (int64_t t = w.first / size; t <= (w.last - 1) / size; ++t) ++first_job[static_cast<size_t>(t) + 1];
        for (size_t t = 1; t < first_job.size(); ++t) first_job[t] += first_job[t - 1];
        std::vector<int32_t> jobs(static_cast<size_t>(first_job.back()));
        std::vector<int64_t> place(first_job.begin(), first_job.end() - 1);
        for (size_t i = 0; i < windows.size(); ++i)
            for (int64_t t = windows[i].first / size; t <= (windows[i].last - 1) / size; ++t) jobs[static_cast<size_t>(place[static_cast<size_t>(t)]++)] = static_cast<int32_t>(i);

#ifdef _OPENMP
        #pragma omp parallel num_threads(team)
#endif
        {
            Tile tile;
            LengthTerms terms;
            std::vector<Sum> sums(static_cast<size_t>(size));
            std::vector<RoughScores::Candidate> best;
            const auto window = [&](const int32_t* job) -> const Window& { return windows[static_cast<size_t>(*job)]; };
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int64_t t = 0; t < n_tiles; ++t) {
                const int32_t *job = jobs.data() + first_job[static_cast<size_t>(t)], *const last_job = jobs.data() + first_job[static_cast<size_t>(t) + 1];
                if (job == last_job) continue;
                tile.build(db, masses, t * size, std::min(n_candidates, (t + 1) * size), set.phospho_losses);
                while (job != last_job) {
                    const Spectrum& s = block.spectra[static_cast<size_t>(window(job).spectrum)];
                    const Peak* peaks = block.peaks[static_cast<size_t>(s.thread)].data() + s.first_peak;
                    const int32_t* stop = job + 1;
                    while (stop != last_job && window(stop).spectrum == window(job).spectrum) ++stop;
                    std::fill_n(sums.begin(), tile.last - tile.first, Sum{});
                    tile.sweep<1>(peaks, s.n_peaks, mass_evidence, masses.proton, sums.data());
                    // Fragments of charge 2 are expected from precursors of charge 3 and more; these come second.
                    for (const bool charge_two : {false, true}) {
                        bool ready = false;
                        for (const int32_t* j = job; j != stop; ++j) {
                            const Window& w = window(j);
                            if ((w.charge >= 3) != charge_two) continue;
                            if (!ready) {
                                if (charge_two) tile.sweep<2>(peaks, s.n_peaks, mass_evidence, masses.proton, sums.data());
                                terms.set(s, tile.shortest, tile.longest, charge_two);
                                ready = true;
                            }
                            const float per_ppm = static_cast<float>(1e6 / (w.mass + w.charge * MASS_PROTON)) * inverse_sigma;
                            Batch batch;
                            best.clear();
                            float bar = std::max(out.bar(w.query), 0.5f * kNever);
                            const int64_t to = std::min<int64_t>(w.last, tile.last);
                            for (int64_t i = std::max<int64_t>(w.first, tile.first); i < to; i += static_cast<int64_t>(kBatch)) {
                                const size_t n = std::min(kBatch, static_cast<size_t>(to - i)), at = static_cast<size_t>(i - tile.first);
                                batch.run(sums.data() + at, tile.length.data() + at, db.sorted_masses.data() + i, n, w.mass, per_ppm, w.prior, terms);
                                for (size_t k = 0; k < n; ++k) {
                                    if (batch.rank[k] < bar) continue;
                                    const int32_t pf_id = static_cast<int32_t>(i + static_cast<int64_t>(k));
                                    const int32_t s_id = db.sequence(db.forms[static_cast<size_t>(pf_id)]);
                                    best.push_back({batch.rank[k], pf_id, s_id, RoughScores::label_free_hash(db, pf_id, w.charge, w.isotope), w.charge, w.isotope});
                                    if (best.size() < 2 * RoughScores::kBest) continue;
                                    RoughScores::keep_distinct_sequences(best);
                                    if (best.size() >= RoughScores::kBest) bar = best.back().score;
                                }
                            }
                            out.add(w.query, best, batch.total);
                        }
                    }
                    job = stop;
                }
            }
        }
    }
    return out;
}

} // namespace cupella

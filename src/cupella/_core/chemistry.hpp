#pragma once
#include <unordered_map>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <cstring>
#include <memory>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

inline constexpr double MASS_PROTON   = 1.007276466621;
inline constexpr double MASS_H2O      = 18.01056468403;
inline constexpr double MASS_NH3      = 17.02654910153;
inline constexpr double MASS_C13_DIFF = 1.00335483507;
inline constexpr double MASS_OX_M     = 15.99491461957;
inline constexpr double MASS_PHOSPHO  = 79.96633089;
inline constexpr double MASS_H3PO4    = 97.97689557;
inline constexpr double MASS_HPO3     = 79.96633089;
inline constexpr double MASS_CARBAM   = 57.02146372057;
inline constexpr double MASS_ACETYL   = 42.0105646837;

// Monoisotopic residue masses (with static carbamidomethyl-C = +57.021464)
inline const std::array<double, 128>& aa_mass_table(bool static_carbam_c = true) {
    static const std::array<double, 128> tbl_c = []() {
        std::array<double, 128> t{};
        t.fill(-1.0);
        t['G'] = 57.02146372057;
        t['A'] = 71.03711378471;
        t['S'] = 87.03202840427;
        t['P'] = 97.05276384885;
        t['V'] = 99.06841391299;
        t['T'] = 101.04767846841;
        t['C'] = 103.00918478471 + MASS_CARBAM;
        t['I'] = 113.08406397713;
        t['L'] = 113.08406397713;
        t['N'] = 114.04292744114;
        t['D'] = 115.02694302383;
        t['Q'] = 128.05857750528;
        t['K'] = 128.09496301400;
        t['E'] = 129.04259308797;
        t['M'] = 131.04048491299;
        t['H'] = 137.05891185750;
        t['F'] = 147.06841391299;
        t['R'] = 156.10111102360;
        t['Y'] = 163.06332853255;
        t['W'] = 186.07931294986;
        return t;
    }();
    static const std::array<double, 128> tbl_nc = [&]() {
        auto t = tbl_c;
        t['C'] = 103.00918478471;
        return t;
    }();
    return static_carbam_c ? tbl_c : tbl_nc;
}

inline std::string normalize_il(std::string_view s) {
    std::string out(s);
    for (char& c : out) if (c == 'I') c = 'L';
    return out;
}

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t fnv1a_64(std::string_view s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

// Senko et al. (1995) averagine C4.9384 H7.7583 N1.3577 O1.4773 S0.0417 (avg mass 111.1254 Da)
// Poisson/binomial approximation for normalized [M0, M+1, M+2] relative intensities
constexpr double AVERAGINE_MASS = 111.1254;
constexpr double AVERAGINE_HEAVY = 4.9384 * 0.010815 + 1.3577 * 0.00368 + 7.7583 * 0.000115 + 0.0417 * 0.0076;
constexpr double AVERAGINE_HEAVY_2 = 1.4773 * 0.00205 + 0.0417 * 0.0429;
inline std::array<double, 3> averagine_envelope3(double neutral_mass) {
    double units = std::max(0.0, neutral_mass) / AVERAGINE_MASS;
    double lam = units * AVERAGINE_HEAVY;
    double p0 = std::exp(-lam);
    double p1 = p0 * lam;
    double p2 = p0 * (0.5 * lam * lam + units * AVERAGINE_HEAVY_2);
    double norm = std::sqrt(p0 * p0 + p1 * p1 + p2 * p2);
    if (norm <= 0.0) return {1.0, 0.0, 0.0};
    return {p0 / norm, p1 / norm, p2 / norm};
}

// Modification encoding per peptidoform: mod_pos[i] in [0, len-1], mod_mass[i] in Da
// For fast DDA/PTM enumeration, pack up to 2 variable mods per peptide (pos1, mass_code1, pos2, mass_code2).
struct Peptidoform {
    int32_t seq_idx = 0;        // index into sequences vector
    int32_t pair_id = 0;        // target-decoy group id (target and its m decoys share pair_id!)
    int32_t decoy_rank = 0;     // 0 = target, 1..m = decoy index
    int32_t orig_pep_id = 0;    // index into unique I/L-normalized target peptide
    int8_t  mod_pos[2] = {-1, -1};
    uint8_t mod_type[2] = {0, 0}; // 0=none, 1=Ox(M), 2=Phospho(STY), 3=pAla(A)
    uint8_t n_mods = 0;
    uint8_t missed = 0;
    uint8_t semi = 0;           // 1 = semi-enzymatic terminus (enzyme_code==1), 0 = canonical cleavage
    double  neutral_mass = 0.0;
};
static_assert(sizeof(Peptidoform) == 32, "Peptidoform must stay 32 bytes");

// A modification code keeps its kind in the low six bits. The two high bits number the decoys that carry the same
// modification at a displaced mass (0: the modification itself).
inline constexpr uint8_t kModKind = 63;
inline constexpr int kModCopies = 3;
inline constexpr uint8_t mod_kind(uint8_t code) noexcept { return code & kModKind; }
inline constexpr uint8_t displaced_code(uint8_t code, int decoy_rank) noexcept { return static_cast<uint8_t>(code | (decoy_rank << 6)); }

// Mass that decoy k adds to a modification. Peptide ions lie on a comb of 1.0005 Da per mass number (averagine), so a
// displacement by whole teeth meets the same density of other ions. Five teeth clear the isotope envelopes of the
// unmodified and of the modified peptide.
inline constexpr double kCombSpacing = 1.0005;
inline constexpr std::array<double, kModCopies> kDisplacement = {5.0 * kCombSpacing, -5.0 * kCombSpacing, -6.0 * kCombSpacing};

inline double mod_type_mass(uint8_t code) {
    switch (code) {
        case 1: return MASS_OX_M;
        case 2: return MASS_PHOSPHO;
        case 3: return MASS_PHOSPHO;
        default: return 0.0;
    }
}

inline double compute_neutral_mass(
    std::string_view seq,
    const std::array<double, 128>& aa,
    uint8_t n_mods = 0,
    const uint8_t* mod_type = nullptr
) {
    double m = MASS_H2O;
    for (unsigned char c : seq) {
        double rm = (c < 128) ? aa[c] : -1.0;
        if (rm < 0.0) return -1.0;
        m += rm;
    }
    for (uint8_t i = 0; i < n_mods; ++i) m += mod_type_mass(mod_type[i]);
    return m;
}

// Compute analytical hydrophobicity iRT proxy (Kyte-Doolittle + length + basicity, dimensionless)
inline double analytical_irt(std::string_view seq) {
    // SSRCalc-like retention coefficients (Krokhin 2006 / retention scale for RP-C18)
    static const std::array<double, 128> rc = []() {
        std::array<double, 128> t{};
        t['W'] = 11.0; t['F'] = 10.5; t['L'] = 9.6; t['I'] = 8.4; t['M'] = 5.8;
        t['V'] = 5.0; t['Y'] = 4.0; t['A'] = 0.8; t['T'] = 0.4; t['P'] = 0.2;
        t['E'] = 0.0; t['D'] = -0.5; t['C'] = -0.8; t['S'] = -0.8; t['Q'] = -0.9;
        t['G'] = -0.9; t['N'] = -1.2; t['R'] = -1.3; t['H'] = -1.3; t['K'] = -1.9;
        return t;
    }();
    const size_t n = seq.size();
    if (n == 0) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = static_cast<unsigned char>(seq[i]);
        double w = (c < 128) ? rc[c] : 0.0;
        if (i == 0) w *= 0.42;
        else if (i == 1) w *= 0.22;
        else if (i == 2) w *= 0.05;
        s += w;
    }
    double kl = 1.0 - 0.027 * std::max(0.0, static_cast<double>(n) - 10.0)
              + 0.014 * std::max(0.0, 10.0 - static_cast<double>(n));
    return (s + 0.0) * std::max(0.25, kl);
}

// Every accepted permutation has the same length and digest membership
// as its target. Only the variable sites and the sequence index vary by
// form. Keep the mass column contiguous for the spectrum range search.
struct DigestFamily {
    uint64_t offset;
    int32_t original;
    uint16_t length;
    uint8_t missed, semi;
};

struct FormKey {
    int32_t rank_slot;
    int8_t mod_pos[2] = {-1, -1};
    uint8_t mod_type[2] = {0, 0};

    uint8_t count() const noexcept {
        return static_cast<uint8_t>((mod_type[0] != 0) + (mod_type[1] != 0));
    }
};
static_assert(sizeof(FormKey) == 8);

// Names the forms of a target and its decoys that have the same modifications: pair << 16 | kinds of the modifications.
inline int64_t form_signature(const Peptidoform& f) noexcept {
    const int a = f.n_mods > 0 ? mod_kind(f.mod_type[0]) : 0, b = f.n_mods > 1 ? mod_kind(f.mod_type[1]) : 0;
    return static_cast<int64_t>(f.pair_id) << 16 | std::min(a, b) << 8 | std::max(a, b);
}

struct DigestDB {
    std::vector<char> seq_chars;
    std::vector<DigestFamily> families;
    std::vector<FormKey> forms;
    std::vector<double> sorted_masses;
    static constexpr int MASS_BIN_LO = 400;
    static constexpr int MASS_BIN_HI = 6001;
    std::vector<int64_t> mass_bin_off;       // 1-Da prefix index into sorted_masses over [MASS_BIN_LO, MASS_BIN_HI]
    std::vector<std::string> protein_names;  // sorted canonical
    // Mapping orig_pep_id -> protein indices (CSR)
    std::vector<int64_t> pep_prot_offsets;
    std::vector<int32_t> pep_prot_ids;
    std::vector<std::string> target_peps_il;
    int32_t n_pairs = 0;
    int32_t n_decoys_per_target = 1;
    bool displaced = false;
    std::array<double, 128> aa_table = aa_mass_table(true);
    double static_nterm_mass = 0.0;
    double static_cterm_mass = 0.0;
    std::array<double, 256> var_mod_mass = []() {
        std::array<double, 256> m{};
        m[1] = MASS_OX_M; m[2] = MASS_PHOSPHO; m[3] = MASS_PHOSPHO;
        return m;
    }();
    bool has_neg_mod = false;

    inline size_t n_sequences() const noexcept {
        return families.size() * static_cast<size_t>(1 + n_decoys_per_target);
    }

    // rank_slot is family * (1 + decoy count) + competition rank.
    // A displaced modification carries the rank in its high bits, but
    // takes its sequence from the target. Ordinary custom modifications
    // may use those bits as part of the modification code itself.
    inline int32_t sequence(const FormKey& form) const noexcept {
        return form.rank_slot - (displaced ? form.mod_type[0] >> 6 : 0);
    }

    inline Peptidoform peptidoform(size_t i) const noexcept {
        const auto& key = forms[i];
        const int32_t pair = key.rank_slot / (1 + n_decoys_per_target);
        const auto& family = families[static_cast<size_t>(pair)];
        Peptidoform pf;
        pf.seq_idx = sequence(key);
        pf.pair_id = pair;
        pf.decoy_rank = key.rank_slot % (1 + n_decoys_per_target);
        pf.orig_pep_id = family.original;
        pf.n_mods = key.count();
        for (int j = 0; j < 2; ++j) {
            pf.mod_pos[j] = key.mod_pos[j];
            pf.mod_type[j] = key.mod_type[j];
        }
        pf.missed = family.missed;
        pf.semi = family.semi;
        pf.neutral_mass = sorted_masses[i];
        return pf;
    }

    inline std::pair<int64_t, int64_t> mass_range(double lo, double hi) const {
        const int64_t n_bins = MASS_BIN_HI - MASS_BIN_LO, n = static_cast<int64_t>(sorted_masses.size());
        int64_t first = 0, last = n;
        if (static_cast<int64_t>(mass_bin_off.size()) == n_bins + 1) {
            first = mass_bin_off[static_cast<size_t>(std::clamp<int64_t>(static_cast<int64_t>(std::floor(lo)) - MASS_BIN_LO, 0, n_bins))];
            last = mass_bin_off[static_cast<size_t>(std::clamp<int64_t>(static_cast<int64_t>(std::floor(hi)) - MASS_BIN_LO + 1, 0, n_bins))];
        }
        const auto a = std::lower_bound(sorted_masses.begin() + first, sorted_masses.begin() + last, lo);
        return {a - sorted_masses.begin(), std::upper_bound(a, sorted_masses.begin() + last, hi) - sorted_masses.begin()};
    }

    inline std::string_view seq_view(int32_t idx) const noexcept {
        const auto& family = families[static_cast<size_t>(idx / (1 + n_decoys_per_target))];
        const int32_t rank = idx % (1 + n_decoys_per_target);
        const uint64_t offset = family.offset + static_cast<uint64_t>(rank) * family.length;
        return std::string_view(seq_chars.data() + offset, family.length);
    }
};

namespace detail {

inline void normalize_il_buf(const char* src, size_t len, char* dst) {
    for (size_t i = 0; i < len; ++i) {
        char c = src[i];
        dst[i] = (c == 'I') ? 'L' : c;
    }
}

inline uint64_t fnv1a_il(const char* src, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(src[i] == 'I' ? 'L' : src[i]);
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool equal_il(const char* a, const char* b, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        char ca = (a[i] == 'I') ? 'L' : a[i];
        char cb = (b[i] == 'I') ? 'L' : b[i];
        if (ca != cb) return false;
    }
    return true;
}

inline int cmp_il(const char* a, size_t la, const char* b, size_t lb) {
    size_t lm = la < lb ? la : lb;
    for (size_t i = 0; i < lm; ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i] == 'I' ? 'L' : a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i] == 'I' ? 'L' : b[i]);
        if (ca != cb) return ca < cb ? -1 : 1;
    }
    if (la != lb) return la < lb ? -1 : 1;
    return 0;
}

// External shard owning an I/L hash (nonspecific and semi-tryptic digests are split into n shards)
inline int ext_shard_of(uint64_t h, int n) {
    return static_cast<int>(static_cast<uint32_t>(h >> 40) % static_cast<uint32_t>(n));
}

// I/L hashes of the targets owned by other external shards, inserted concurrently while digesting.
// Open addressing in one allocation; 0 marks an empty slot, so a hash of 0 always reads as present.
struct ForeignILSet {
    std::unique_ptr<std::atomic<uint64_t>[]> slots;
    size_t cap = 0;

    void reserve(size_t n) {
        cap = n * 2 + 1;
        slots = std::make_unique<std::atomic<uint64_t>[]>(cap);
    }
    size_t home(uint64_t h) const { return static_cast<size_t>((((h ^ (h >> 32)) & 0xFFFFFFFFULL) * cap) >> 32); }
    void prefetch(uint64_t h) const {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&slots[home(h)], 1);
#endif
    }
    // First slot at or after home(h) that holds h or nothing; cur receives what it holds
    size_t probe(uint64_t h, uint64_t& cur) const {
        size_t i = home(h);
        while ((cur = slots[i].load(std::memory_order_relaxed)) != 0 && cur != h) i = i + 1 == cap ? 0 : i + 1;
        return i;
    }
    void insert(uint64_t h) {
        uint64_t cur;
        size_t i = probe(h, cur);
        while (cur != h && !slots[i].compare_exchange_strong(cur, h, std::memory_order_relaxed)) i = probe(h, cur);
    }
    bool contains(uint64_t h) const {
        uint64_t cur;
        probe(h, cur);
        return cur == h;
    }
};

// For a full set of partitions the count and fill passes also give an
// exact packed index of all target hashes. One range per addressable
// residue (rounded down to a power of two) keeps the directory linear
// in the FASTA size, not in the number of peptide lengths.
struct TargetRanges {
    std::unique_ptr<std::atomic<size_t>[]> start;
    std::vector<uint64_t> hashes;
    size_t count = 0;

    void prepare(const std::vector<std::string>& proteins) {
        size_t size = 0;
        for (const auto& p : proteins) size += p.size();
        count = std::bit_floor(std::max<size_t>(1, size));
        start = std::make_unique<std::atomic<size_t>[]>(count + 1);
    }
    size_t home(uint64_t h) const { return static_cast<size_t>(h ^ (h >> 32)) & (count - 1); }
    void tally(uint64_t h) { start[home(h)].fetch_add(1, std::memory_order_relaxed); }
    void reserve(size_t n) {
        size_t end = 0;
        for (size_t i = 0; i < count; ++i) {
            end += start[i].load(std::memory_order_relaxed);
            start[i].store(end, std::memory_order_relaxed);
        }
        if (end != n) throw std::logic_error("inconsistent digest window counts");
        start[count].store(n, std::memory_order_relaxed);
        hashes.resize(n);
    }
    void insert(uint64_t h) {
        // Fill backwards. On completion each counter points at the first
        // element of its range; the next counter points one past the last.
        const size_t end = start[home(h)].fetch_sub(1, std::memory_order_relaxed);
        hashes[end - 1] = h;
    }
    bool contains(uint64_t h) const {
        if (h == 0) return true;  // Same sentinel rule as ForeignILSet.
        const size_t i = home(h);
        const size_t end = start[i + 1].load(std::memory_order_relaxed);
        for (size_t j = start[i].load(std::memory_order_relaxed); j < end; ++j)
            if (hashes[j] == h) return true;
        return false;
    }
};

// A peptide's source is a span in the canonical protein order, not a copy of its text.
struct DigestWindow {
    int32_t pid;
    uint32_t offset;
    uint16_t length;
    uint8_t missed, semi;
};

// Once a partition has been read, its canonical windows and the chosen permutation
// numbers suffice to reconstruct it. Retain every protein link of a shared peptide.
struct DigestSlice {
    std::vector<DigestWindow> windows;
    std::vector<std::pair<int32_t, int32_t>> shared;
    std::vector<uint8_t> attempts;
    bool ready = false;
};

struct DigestPartitions {
    std::mutex mutex;
    using Source = std::tuple<std::vector<std::string>, std::vector<std::string>, int, int, int, int, int, int,
                              std::array<double, 128>, std::vector<std::tuple<int, std::string, double>>, uint64_t>;
    std::unique_ptr<Source> source;
    std::vector<DigestSlice> part;
    TargetRanges all;
    size_t remaining = 0;
};

// Visit every admissible span exactly once per occurrence. The collector chooses
// whether to count, partition, or materialize it; none of those operations changes
// the enzyme or length rules.
template<class Add>
inline void visit_windows(const std::string& seq, int min_len, int max_len, int max_missed,
                          int enzyme_code, std::vector<size_t>& cuts, Add&& add_occ) {
    const size_t n = seq.size();
    if (n < static_cast<size_t>(min_len)) return;
    if (enzyme_code == 8) {
        // The entries are peptides as they stand; K or R inside still counts as a missed cleavage.
        int inside = 0;
        for (size_t i = 0; i + 1 < n; ++i) inside += (seq[i] == 'K' || seq[i] == 'R') && seq[i + 1] != 'P';
        if (n <= static_cast<size_t>(max_len)) add_occ(0, n, static_cast<uint8_t>(std::min(254, inside)));
    } else if (enzyme_code == 5) {
        // Non-specific / HLA-I immunopeptidomics: all contiguous windows [min_len, max_len]
        for (size_t s0 = 0; s0 + static_cast<size_t>(min_len) <= n; ++s0) {
            const size_t lim = std::min(n, s0 + static_cast<size_t>(max_len));
            for (size_t s1 = s0 + static_cast<size_t>(min_len); s1 <= lim; ++s1) {
                add_occ(s0, s1, 0);
            }
        }
    } else {
        auto is_cut = [&](size_t i) -> bool {
            const char c = seq[i], nxt = seq[i + 1];
            if (enzyme_code == 2) return (c == 'K') && nxt != 'P';
            if (enzyme_code == 3) return (c == 'F' || c == 'W' || c == 'Y' || c == 'L') && nxt != 'P';
            if (enzyme_code == 4) return (c == 'E' || c == 'D') && nxt != 'P';
            if (enzyme_code == 6) return (nxt == 'D');  // Asp-N: N-terminal of D
            if (enzyme_code == 7) return (c == 'R') && nxt != 'P';  // Arg-C: C-terminal of R
            return (c == 'K' || c == 'R') && nxt != 'P';
        };
        cuts.clear();
        cuts.push_back(0);
        for (size_t i = 0; i + 1 < n; ++i) {
            if (is_cut(i)) cuts.push_back(i + 1);
        }
        cuts.push_back(n);
        for (size_t i = 0; i + 1 < cuts.size(); ++i) {
            for (int mc = 0; mc <= max_missed; ++mc) {
                if (i + 1 + static_cast<size_t>(mc) >= cuts.size()) break;
                const size_t s0 = cuts[i], s1 = cuts[i + 1 + static_cast<size_t>(mc)];
                add_occ(s0, s1, static_cast<uint8_t>(mc));
                if (i == 0 && seq[0] == 'M' && s1 > 1) {
                    add_occ(1, s1, static_cast<uint8_t>(mc));
                }
                if (enzyme_code == 1) {
                    // Semi-tryptic: ragged C-terminus from tryptic N-term s0 (and N-term M-clipped 1), and ragged N-terminus to tryptic C-term s1
                    const size_t len_full = s1 - s0;
                    if (len_full > static_cast<size_t>(min_len)) {
                        for (size_t e = s0 + static_cast<size_t>(min_len); e < s1; ++e) {
                            add_occ(s0, e, static_cast<uint8_t>(mc), 1);
                        }
                        if (i == 0 && seq[0] == 'M' && s1 > 1 + static_cast<size_t>(min_len)) {
                            for (size_t e = 1 + static_cast<size_t>(min_len); e < s1; ++e) {
                                add_occ(1, e, static_cast<uint8_t>(mc), 1);
                            }
                        }
                        for (size_t b = s0 + 1; b + static_cast<size_t>(min_len) <= s1; ++b) {
                            if (i == 0 && seq[0] == 'M' && b == 1) continue;
                            add_occ(b, s1, static_cast<uint8_t>(mc), 1);
                        }
                    }
                }
            }
        }
        if (n <= static_cast<size_t>(max_len)) {
            uint8_t n_int = static_cast<uint8_t>(std::min<size_t>(254, cuts.size() >= 2 ? cuts.size() - 2 : 0));
            add_occ(0, n, n_int);
        }
    }
}

// Compact read-only open-addressing hash set for I/L-normalized target strings (interleaved 8-byte slots)
struct FlatILSet {
    struct Slot {
        uint32_t tag;
        int32_t idx; // -1 = empty
    };
    std::vector<Slot> slots;
    size_t mask = 0;
    const std::vector<std::string>* strings = nullptr;
    ForeignILSet foreign; // unused when unsharded
    const TargetRanges* all = nullptr;
    int ext_shard_idx = 0;
    int ext_n_shards = 1;

    void build(const std::vector<std::string>& strs, const std::vector<uint64_t>& pre_hashes) {
        strings = &strs;
        size_t cap = 16;
        while (cap < strs.size() * 2 + 8) cap <<= 1;
        mask = cap - 1;
        slots.assign(cap, Slot{0U, -1});
        for (int32_t i = 0; i < static_cast<int32_t>(strs.size()); ++i) {
            uint64_t h = pre_hashes[static_cast<size_t>(i)];
            uint32_t tag = static_cast<uint32_t>(h ^ (h >> 32));
            size_t slot = static_cast<size_t>(tag) & mask;
            const std::string& s = strs[static_cast<size_t>(i)];
            while (slots[slot].idx != -1) {
                if (slots[slot].tag == tag && strs[static_cast<size_t>(slots[slot].idx)] == s) break;
                slot = (slot + 1) & mask;
            }
            if (slots[slot].idx == -1) {
                slots[slot].tag = tag;
                slots[slot].idx = i;
            }
        }
    }

    inline bool contains_il(const char* s, size_t len, uint64_t h) const {
        if (ext_n_shards > 1 && ext_shard_of(h, ext_n_shards) != ext_shard_idx) return all ? all->contains(h) : foreign.contains(h);
        if (slots.empty()) return false;
        uint32_t tag = static_cast<uint32_t>(h ^ (h >> 32));
        size_t slot = static_cast<size_t>(tag) & mask;
        while (slots[slot].idx != -1) {
            if (slots[slot].tag == tag) {
                const std::string& ref = (*strings)[static_cast<size_t>(slots[slot].idx)];
                if (ref.size() == len && std::memcmp(ref.data(), s, len) == 0) return true;
            }
            slot = (slot + 1) & mask;
        }
        return false;
    }
};

// Deterministic Fisher-Yates interior-shuffled paired decoy generator, zero heap allocation in common case.
// Writes m distinct I/L-collision-free decoys of length seq.size() contiguously into out_flat.
inline bool generate_paired_decoys_fast(
    std::string_view seq,
    int m,
    const FlatILSet& forbidden,
    char* out_flat,
    bool fix_nterm = false,
    bool fix_cterm = false,
    int enzyme_code = 0,
    uint8_t* attempts = nullptr, bool replay = false,
    uint64_t decoy_seed = 0ULL
) {
    const size_t n = seq.size();
    if (n < 3 || m <= 0) return false;
    const char cb = seq.back();
    // Asp-N (6) cleaves N-terminal of D -> preserve N-terminus in decoys; other non-tryptic
    // proteases (1..5, 7) preserve C-terminus; trypsin (0) preserves K/R C-terminus.
    bool enz_nterm = (enzyme_code == 6);
    bool enz_cterm = (enzyme_code == 0) ? (cb == 'K' || cb == 'R') : (enzyme_code != 6);
    bool keep_nterm = fix_nterm || enz_nterm;
    bool keep_cterm = fix_cterm || enz_cterm;
    size_t start = keep_nterm ? 1 : 0;
    size_t end = keep_cterm ? (n - 1) : n;
    if (end <= start + 1) return false;

    char seq_il_buf[128];
    char cand_buf[128];
    char cand_il_buf[128];
    std::string seq_il_heap, cand_heap, cand_il_heap;
    char* seq_il = seq_il_buf;
    char* cand = cand_buf;
    char* cand_il = cand_il_buf;
    if (n > 128) {
        seq_il_heap.resize(n); seq_il = seq_il_heap.data();
        cand_heap.resize(n); cand = cand_heap.data();
        cand_il_heap.resize(n); cand_il = cand_il_heap.data();
    }
    normalize_il_buf(seq.data(), n, seq_il);
    uint64_t seq_h = fnv1a_64(std::string_view(seq_il, n));
    uint64_t seed = seq_h ^ 0xA5A55A5A12345678ULL ^ decoy_seed;

    const size_t cap_loc = static_cast<size_t>(m + 1);
    const bool use_stack_loc = (cap_loc <= 8 && n <= 128);
    uint64_t local_h_buf[8];
    char local_c_buf[8 * 128];
    std::vector<uint64_t> local_h_vec;
    std::vector<char> local_c_vec;
    uint64_t* local_h = local_h_buf;
    char* local_c = local_c_buf;
    if (!use_stack_loc) {
        local_h_vec.resize(cap_loc);
        local_c_vec.resize(cap_loc * n);
        local_h = local_h_vec.data();
        local_c = local_c_vec.data();
    }
    local_h[0] = seq_h;
    std::memcpy(local_c, seq_il, n);
    size_t nloc = 1;

    for (int k = 0; k < m; ++k) {
        bool placed = false;
        if (replay && attempts[k] == UINT8_MAX) return false;
        for (int attempt = 0; attempt < 254; ++attempt) {
            std::memcpy(cand, seq.data(), n);
            for (size_t i = end - 1; i > start; --i) {
                size_t j = start + static_cast<size_t>(splitmix64(seed) % (i - start + 1));
                std::swap(cand[i], cand[j]);
            }
            // Replay exactly the draw originally accepted, consuming the same generator
            // stream on retries. The target and the permutation rules are immutable.
            if (replay) {
                if (attempt != attempts[k]) continue;
                std::memcpy(out_flat + static_cast<size_t>(k) * n, cand, n);
                placed = true;
                break;
            }
            normalize_il_buf(cand, n, cand_il);
            uint64_t ch = fnv1a_64(std::string_view(cand_il, n));
            bool dup = false;
            for (size_t t = 0; t < nloc; ++t) {
                if (local_h[t] == ch && std::memcmp(local_c + t * n, cand_il, n) == 0) {
                    dup = true;
                    break;
                }
            }
            if (!dup && !forbidden.contains_il(cand_il, n, ch)) {
                if (attempts) attempts[k] = static_cast<uint8_t>(attempt);
                local_h[nloc] = ch;
                std::memcpy(local_c + nloc * n, cand_il, n);
                ++nloc;
                std::memcpy(out_flat + static_cast<size_t>(k) * n, cand, n);
                placed = true;
                break;
            }
        }
        if (!placed) return false;
    }
    return true;
}

} // namespace detail

inline DigestDB build_digest_db(
    const std::vector<std::string>& prot_names,
    const std::vector<std::string>& prot_seqs,
    int min_len,
    int max_len,
    int max_missed,
    int n_decoys_per_target,
    bool var_ox_m,
    bool var_phospho_sty,
    bool var_pala,
    int max_var_mods,
    bool static_carbam_c,
    int n_threads = 0,
    const std::vector<std::tuple<int, std::string, double>>& custom_var_mods = {},
    const std::vector<std::pair<std::string, double>>& custom_static_mods = {},
    int enzyme_code = 0,
    int ext_shard_idx = 0,
    int ext_n_shards = 1,
    bool displaced_decoys = false,
    detail::DigestPartitions* index = nullptr,
    uint64_t decoy_seed = 0ULL
) {
    DigestDB db;
    if (n_decoys_per_target < 0 || n_decoys_per_target == std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("digest rank count must fit a positive int32");
    db.n_decoys_per_target = n_decoys_per_target;
    db.displaced = displaced_decoys;
    db.aa_table = aa_mass_table(static_carbam_c);
    for (const auto& sm : custom_static_mods) {
        const std::string& tgt = sm.first;
        const double dm = sm.second;
        if (tgt == "N-term" || tgt == "nterm") {
            db.static_nterm_mass += dm;
            if (db.static_nterm_mass < 0.0) db.has_neg_mod = true;
        } else if (tgt == "C-term" || tgt == "cterm") {
            db.static_cterm_mass += dm;
            if (db.static_cterm_mass < 0.0) db.has_neg_mod = true;
        } else {
            for (unsigned char c : tgt) {
                if (c < 128 && db.aa_table[c] > 0.0) {
                    db.aa_table[c] += dm;
                    if (db.aa_table[c] <= 0.0) db.has_neg_mod = true;
                }
            }
        }
    }
    struct CustomVarSpec { uint8_t code; int site; uint8_t res_mask[128]; double mass; };
    std::vector<CustomVarSpec> cvar;
    cvar.reserve(custom_var_mods.size());
    for (size_t i = 0; i < custom_var_mods.size() && i < 250; ++i) {
        CustomVarSpec sp{};
        sp.code = static_cast<uint8_t>(4 + i);
        sp.site = std::get<0>(custom_var_mods[i]);
        sp.mass = std::get<2>(custom_var_mods[i]);
        const auto& rstr = std::get<1>(custom_var_mods[i]);
        if (rstr.empty()) sp.res_mask[0] = 1;
        for (unsigned char c : rstr) {
            if (c < 128) sp.res_mask[c] = 1;
        }
        db.var_mod_mass[sp.code] = sp.mass;
        if (sp.mass < 0.0) db.has_neg_mod = true;
        cvar.push_back(sp);
    }
    if (displaced_decoys) {
        if (n_decoys_per_target > kModCopies || cvar.size() + 4 > kModKind) throw std::invalid_argument("build_digest_db: too many decoys or modifications for displaced decoys");
        for (int k = 1; k <= kModCopies; ++k) {
            for (uint8_t code = 1; code < 4 + cvar.size(); ++code) {
                const double mass = db.var_mod_mass[code] + kDisplacement[static_cast<size_t>(k - 1)];
                db.var_mod_mass[displaced_code(code, k)] = mass;
                if (mass < 0.0) db.has_neg_mod = true;
            }
        }
    }
    const auto& aa = db.aa_table;

#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    if (nt < 1) nt = 1;
#else
    (void)n_threads;
    int nt = 1;
#endif

    if (prot_names.size() != prot_seqs.size()) throw std::invalid_argument("different lengths for protein names and sequences");
    if (ext_n_shards <= 0 || ext_shard_idx < 0 || ext_shard_idx >= ext_n_shards)
        throw std::invalid_argument("invalid external digest partition");
    if (prot_names.size() > static_cast<size_t>(INT32_MAX)) throw std::overflow_error("too many proteins");
    for (const auto& s : prot_seqs)
        if (s.size() > UINT32_MAX) throw std::overflow_error("protein exceeds digest offset range");

    // Canonicalize protein order by name so FASTA row permutation is 100% invariant
    std::vector<size_t> order(prot_names.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return prot_names[a] < prot_names[b] || (prot_names[a] == prot_names[b] && prot_seqs[a] < prot_seqs[b]);
    });
    db.protein_names.reserve(order.size());
    for (size_t idx : order) db.protein_names.push_back(prot_names[idx]);

    // Step 1: Parallel tryptic digestion (plus intact admission for entries <= max_len) partitioned into 64 hash shards
    constexpr int N_SHARDS = 64;
    struct RawOcc {
        uint64_t hash;
        int32_t pid;
        uint32_t off;
        uint16_t len;
        uint8_t missed;
        uint8_t semi;
    };
    std::vector<std::vector<std::vector<RawOcc>>> tl_shards(static_cast<size_t>(nt), std::vector<std::vector<RawOcc>>(N_SHARDS));
    const int32_t n_prots = static_cast<int32_t>(order.size());

    const bool keep_foreign = ext_n_shards > 1 && n_decoys_per_target > 0;
    detail::FlatILSet forbidden_il;
    forbidden_il.ext_shard_idx = ext_shard_idx;
    forbidden_il.ext_n_shards = ext_n_shards;
    const auto valid = [&](const std::string& seq, size_t begin, size_t end) {
        for (size_t j = begin; j < end; ++j) {
            const auto ch = static_cast<unsigned char>(seq[j]);
            if (ch >= aa.size() || aa[ch] < 0.0) return false;
        }
        return true;
    };
    auto length_ok = [&](size_t n) {
        return n >= static_cast<size_t>(min_len) && n <= static_cast<size_t>(max_len) && n <= UINT16_MAX;
    };
    auto protein = [&](int32_t pid) -> const std::string& { return prot_seqs[order[static_cast<size_t>(pid)]]; };
    const auto saved = [&](const detail::DigestWindow& w) {
        return std::string_view(protein(w.pid).data() + w.offset, w.length);
    };

    // Repeated searches traverse every shard. Count and fill a single partition of
    // the input spans; each logical slice owns its part of every destination.
    std::unique_lock<std::mutex> lock;
    detail::DigestSlice* cached = nullptr;
    if (index) {
        lock = std::unique_lock<std::mutex>(index->mutex);
        const auto source = std::tie(prot_names, prot_seqs, min_len, max_len, max_missed, enzyme_code,
                                     ext_n_shards, n_decoys_per_target, aa, custom_var_mods, decoy_seed);
        if (index->source && *index->source != source)
            throw std::invalid_argument("digest partitions belong to a different input");
        if (!index->source) {
            const size_t count = static_cast<size_t>(ext_n_shards);
            std::vector<detail::DigestSlice> parts(count);
            detail::TargetRanges all;
            if (keep_foreign) all.prepare(prot_seqs);
            std::vector<size_t> offsets(count * static_cast<size_t>(nt));
            for (int pass = 0; pass < 2; ++pass) {
                if (pass == 1) {
                    size_t total = 0;
                    for (size_t s = 0; s < count; ++s) {
                        size_t n = 0;
                        for (int t = 0; t < nt; ++t) {
                            auto& cursor = offsets[static_cast<size_t>(t) * count + s];
                            n += std::exchange(cursor, n);
                        }
                        parts[s].windows.resize(n);
                        total += n;
                    }
                    if (keep_foreign) all.reserve(total);
                }
#ifdef _OPENMP
                #pragma omp parallel for num_threads(nt) schedule(static)
#endif
                for (int t = 0; t < nt; ++t) {
                    auto* pos = offsets.data() + static_cast<size_t>(t) * count;
                    std::vector<size_t> cuts;
                    for (int64_t g = t; g < n_prots; g += nt) {
                        const auto pid = static_cast<int32_t>(g);
                        const std::string& seq = protein(pid);
                        auto emit = [&](size_t b, size_t e, uint8_t mc, uint8_t semi = 0) {
                            if (!length_ok(e - b) || !valid(seq, b, e)) return;
                            uint64_t h = detail::fnv1a_il(seq.data() + b, e - b);
                            size_t s = static_cast<size_t>(detail::ext_shard_of(h, ext_n_shards));
                            size_t out = pos[s]++;
                            if (pass == 0) {
                                if (keep_foreign) all.tally(h);
                                return;
                            }
                            parts[s].windows[out] = {pid, static_cast<uint32_t>(b), static_cast<uint16_t>(e - b), mc, semi};
                            if (keep_foreign) all.insert(h);
                        };
                        detail::visit_windows(seq, min_len, max_len, max_missed, enzyme_code, cuts, emit);
                    }
                }
            }
            index->part = std::move(parts);
            index->all = std::move(all);
            index->remaining = count;
            index->source = std::make_unique<detail::DigestPartitions::Source>(source);
        }
        cached = &index->part[static_cast<size_t>(ext_shard_idx)];
        if (keep_foreign) forbidden_il.all = &index->all;
    }
    const bool replay = cached && cached->ready;
    detail::DigestSlice created;
    auto& slice = replay ? *cached : created;
    const auto raw_at = [&](size_t i) { return saved(slice.windows[i]); };
    const size_t group_sz = static_cast<size_t>(1 + n_decoys_per_target);
    std::vector<uint64_t> byte_offset;
    uint64_t bytes = 0;
    db.pep_prot_offsets.push_back(0);
    if (!replay) {
        if (cached) {
            // Only this shard's windows need the extra hash used for local deduplication.
#ifdef _OPENMP
            #pragma omp parallel for num_threads(nt) schedule(static)
#endif
            for (int t = 0; t < nt; ++t) {
                const size_t n = cached->windows.size();
                auto& my = tl_shards[static_cast<size_t>(t)];
                const size_t first = n * static_cast<size_t>(t) / static_cast<size_t>(nt);
                const size_t last = n * static_cast<size_t>(t + 1) / static_cast<size_t>(nt);
                for (size_t j = first; j < last; ++j) {
                    const auto& w = cached->windows[j];
                    const auto seq = saved(w);
                    uint64_t h = detail::fnv1a_il(seq.data(), seq.size());
                    auto& dst = my[static_cast<size_t>((h >> 24) & (N_SHARDS - 1))];
                    dst.push_back({h, w.pid, w.offset, w.length, w.missed, w.semi});
                }
            }
        } else {
            size_t n_windows = 0;
            for (int pass = keep_foreign ? 0 : 1; pass < 2; ++pass)
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
#else
                int tid = 0;
#endif
                auto& my_shards = tl_shards[static_cast<size_t>(tid)];
                std::vector<size_t> cuts;
                cuts.reserve(256);
                std::vector<uint64_t> my_foreign; // hashes of one protein, inserted once their slots are prefetched

#ifdef _OPENMP
        #pragma omp single
#endif
                if (keep_foreign && pass == 1) forbidden_il.foreign.reserve(n_windows);

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 64) reduction(+ : n_windows)
#endif
                for (int32_t pid = 0; pid < n_prots; ++pid) {
                    const std::string& seq = prot_seqs[order[static_cast<size_t>(pid)]];
                    auto add_occ = [&](size_t s0, size_t s1, uint8_t mc, uint8_t semi = 0) {
                        size_t len = s1 - s0;
                        if (!length_ok(len)) return;
                        if (pass == 0) {
                            ++n_windows;
                            return;
                        }
                        if (!valid(seq, s0, s1)) return;
                        uint64_t h = detail::fnv1a_il(seq.data() + s0, len);
                        if (ext_n_shards > 1 && detail::ext_shard_of(h, ext_n_shards) != ext_shard_idx) {
                            if (keep_foreign) {
                                forbidden_il.foreign.prefetch(h);
                                my_foreign.push_back(h);
                            }
                            return;
                        }
                        size_t sh = static_cast<size_t>((h >> 24) & (N_SHARDS - 1));
                        my_shards[sh].push_back(RawOcc{h, pid, static_cast<uint32_t>(s0), static_cast<uint16_t>(len), mc, semi});
                    };
                    detail::visit_windows(seq, min_len, max_len, max_missed, enzyme_code, cuts, add_occ);
                    for (uint64_t h : my_foreign) forbidden_il.foreign.insert(h);
                    my_foreign.clear();
                }
            }

        }
        // Step 2: Parallel per-shard deduplication (deterministic canonical raw_seq, min missed, sorted unique pids)
        struct PepAcc {
            uint64_t il_hash = 0;
            std::string_view raw_seq;
            int32_t pid;
            uint32_t offset;
            std::string il_seq;
            uint8_t missed = 255;
            uint8_t semi = 1;
            std::vector<int32_t> prots;
        };
        std::vector<std::vector<PepAcc>> shard_accs(N_SHARDS);

#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
#endif
        for (int sh = 0; sh < N_SHARDS; ++sh) {
            size_t tot = 0;
            for (int t = 0; t < nt; ++t) tot += tl_shards[static_cast<size_t>(t)][static_cast<size_t>(sh)].size();
            if (tot == 0) continue;
            std::vector<RawOcc> occs;
            occs.reserve(tot);
            for (int t = 0; t < nt; ++t) {
                auto& v = tl_shards[static_cast<size_t>(t)][static_cast<size_t>(sh)];
                occs.insert(occs.end(), v.begin(), v.end());
                v.clear();
                v.shrink_to_fit();
            }
            std::sort(occs.begin(), occs.end(), [&](const RawOcc& a, const RawOcc& b) {
                if (a.hash != b.hash) return a.hash < b.hash;
                const std::string& sa = prot_seqs[order[static_cast<size_t>(a.pid)]];
                const std::string& sb = prot_seqs[order[static_cast<size_t>(b.pid)]];
                int c = detail::cmp_il(sa.data() + a.off, a.len, sb.data() + b.off, b.len);
                if (c != 0) return c < 0;
                if (a.pid != b.pid) return a.pid < b.pid;
                if (a.semi != b.semi) return a.semi < b.semi;
                return a.missed < b.missed;
            });
            auto& out = shard_accs[static_cast<size_t>(sh)];
            out.reserve(occs.size() / 2 + 1);
            size_t i = 0;
            while (i < occs.size()) {
                const RawOcc& first = occs[i];
                const std::string& sf = prot_seqs[order[static_cast<size_t>(first.pid)]];
                std::string_view svf(sf.data() + first.off, first.len);
                PepAcc pa;
                pa.il_hash = first.hash;
                pa.raw_seq = svf;
                pa.pid = first.pid;
                pa.offset = first.off;
                pa.il_seq = normalize_il(svf);
                pa.missed = first.missed;
                pa.semi = first.semi;
                pa.prots.push_back(first.pid);
                size_t j = i + 1;
                while (j < occs.size() && occs[j].hash == first.hash && occs[j].len == first.len) {
                    const std::string& sj = prot_seqs[order[static_cast<size_t>(occs[j].pid)]];
                    if (!detail::equal_il(sf.data() + first.off, sj.data() + occs[j].off, first.len)) break;
                    std::string_view svj(sj.data() + occs[j].off, occs[j].len);
                    if (occs[j].semi < pa.semi) pa.semi = occs[j].semi;
                    if (occs[j].missed < pa.missed) pa.missed = occs[j].missed;
                    if (svj < pa.raw_seq) {
                        pa.raw_seq = svj;
                        pa.pid = occs[j].pid;
                        pa.offset = occs[j].off;
                    }
                    if (pa.prots.back() != occs[j].pid) pa.prots.push_back(occs[j].pid);
                    ++j;
                }
                out.push_back(std::move(pa));
                i = j;
            }
        }

        // Flatten and canonically sort unique peptides by precomputed il_seq (parallel 128-bucket on first AA)
        std::vector<PepAcc> accs;
        size_t n_uniq = 0;
        for (int sh = 0; sh < N_SHARDS; ++sh) n_uniq += shard_accs[static_cast<size_t>(sh)].size();
        if (n_uniq > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
            throw std::overflow_error("digest exceeds int32 peptide indexing; use more shards");
        accs.reserve(n_uniq);
        for (int sh = 0; sh < N_SHARDS; ++sh) {
            for (auto& pa : shard_accs[static_cast<size_t>(sh)]) accs.push_back(std::move(pa));
            shard_accs[static_cast<size_t>(sh)].clear();
            shard_accs[static_cast<size_t>(sh)].shrink_to_fit();
        }

        std::vector<std::vector<int32_t>> alpha_b(128);
        for (int32_t i = 0; i < static_cast<int32_t>(accs.size()); ++i) {
            unsigned char c = accs[static_cast<size_t>(i)].il_seq.empty() ? 0 : static_cast<unsigned char>(accs[static_cast<size_t>(i)].il_seq[0]);
            if (c >= 128) c = 127;
            alpha_b[c].push_back(i);
        }
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
#endif
        for (int c = 0; c < 128; ++c) {
            auto& v = alpha_b[static_cast<size_t>(c)];
            if (v.size() > 1) {
                std::sort(v.begin(), v.end(), [&](int32_t a, int32_t b) {
                    return accs[static_cast<size_t>(a)].il_seq < accs[static_cast<size_t>(b)].il_seq;
                });
            }
        }
        std::vector<int32_t> pord;
        pord.reserve(n_uniq);
        for (int c = 0; c < 128; ++c) {
            pord.insert(pord.end(), alpha_b[static_cast<size_t>(c)].begin(), alpha_b[static_cast<size_t>(c)].end());
        }

        db.target_peps_il.reserve(n_uniq);
        std::vector<uint64_t> target_hashes;
        target_hashes.reserve(n_uniq);
        slice.windows.reserve(n_uniq);
        db.pep_prot_offsets.reserve(n_uniq + 1);
        for (int32_t old_id : pord) {
            auto& pa = accs[static_cast<size_t>(old_id)];
            const int32_t id = static_cast<int32_t>(slice.windows.size());
            slice.windows.push_back({pa.pid, pa.offset, static_cast<uint16_t>(pa.raw_seq.size()), pa.missed, pa.semi});
            db.target_peps_il.push_back(std::move(pa.il_seq));
            target_hashes.push_back(pa.il_hash);
            for (int32_t pr : pa.prots) {
                db.pep_prot_ids.push_back(pr);
                if (cached && pa.prots.size() > 1) slice.shared.emplace_back(id, pr);
            }
            db.pep_prot_offsets.push_back(static_cast<int64_t>(db.pep_prot_ids.size()));
        }
        forbidden_il.build(db.target_peps_il, target_hashes);
        if (cached) slice.attempts.assign(n_uniq * static_cast<size_t>(n_decoys_per_target), UINT8_MAX);
    } else {
        db.target_peps_il.resize(slice.windows.size());
#ifdef _OPENMP
        #pragma omp parallel for num_threads(nt) schedule(static)
#endif
        for (size_t i = 0; i < slice.windows.size(); ++i)
            db.target_peps_il[i] = normalize_il(raw_at(i));
        db.pep_prot_offsets.reserve(slice.windows.size() + 1);
        db.pep_prot_ids.reserve(slice.windows.size());
        size_t next = 0;
        for (size_t i = 0; i < slice.windows.size(); ++i) {
            const size_t first = next;
            while (next < slice.shared.size() && slice.shared[next].first == static_cast<int32_t>(i))
                db.pep_prot_ids.push_back(slice.shared[next++].second);
            if (next == first) db.pep_prot_ids.push_back(slice.windows[i].pid);
            db.pep_prot_offsets.push_back(static_cast<int64_t>(db.pep_prot_ids.size()));
        }
    }

    const size_t n_uniq = slice.windows.size();
    const int32_t n_u = static_cast<int32_t>(n_uniq);
    const bool has_var = (max_var_mods > 0 && (var_ox_m || var_phospho_sty || var_pala || !cvar.empty()));
    byte_offset.reserve(n_uniq);
    for (const auto& window : slice.windows) {
        byte_offset.push_back(bytes);
        bytes += window.length * group_sz;
    }
    db.seq_chars.resize(static_cast<size_t>(bytes));
    std::vector<uint8_t> pair_ok(static_cast<size_t>(n_u), 0);
    std::vector<uint32_t> pf_counts(static_cast<size_t>(n_u), 0);
    std::vector<double> base_masses(static_cast<size_t>(n_u), 0.0);

    auto collect_sites = [&](std::string_view s, int8_t* spos, uint8_t* stype) -> size_t {
        size_t ns = 0;
        const size_t slen = std::min<size_t>(s.size(), 120);
        for (const auto& cv : cvar) {
            if (cv.site == 1 && slen > 0 && ns < 256) {
                if (cv.res_mask[static_cast<unsigned char>(s[0])] || cv.res_mask[0]) {
                    spos[ns] = 0; stype[ns] = cv.code; ++ns;
                }
            } else if (cv.site == 2 && slen > 0 && ns < 256) {
                if (cv.res_mask[static_cast<unsigned char>(s[slen - 1])] || cv.res_mask[0]) {
                    spos[ns] = static_cast<int8_t>(slen - 1); stype[ns] = cv.code; ++ns;
                }
            }
        }
        for (size_t i = 0; i < slen && ns < 256; ++i) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (var_ox_m && c == 'M' && ns < 256) { spos[ns] = static_cast<int8_t>(i); stype[ns] = 1; ++ns; }
            if (var_phospho_sty && (c == 'S' || c == 'T' || c == 'Y') && ns < 256) { spos[ns] = static_cast<int8_t>(i); stype[ns] = 2; ++ns; }
            if (var_pala && c == 'A' && ns < 256) { spos[ns] = static_cast<int8_t>(i); stype[ns] = 3; ++ns; }
            for (const auto& cv : cvar) {
                if (cv.site == 0 && c < 128 && cv.res_mask[c] && ns < 256) {
                    spos[ns] = static_cast<int8_t>(i); stype[ns] = cv.code; ++ns;
                }
            }
        }
        return ns;
    };

    // A modified form can be wrong in two ways: something else was matched, or the peptide is there but not its
    // modification, and the form lives on the fragments of the unmodified peptide. The first is what a decoy with a
    // shuffled sequence shows. With `displaced_decoys` each decoy also has the forms of the second: the sequence and the sites
    // of the target, and the modification at a mass that no modification has. The better of the two competes.
    // `displaced`: number of the decoy whose displaced forms are meant (0: all forms of the sequence itself).
    auto count_forms = [&](std::string_view s, double base_m, int displaced) -> uint32_t {
        if (base_m < 400.0 || base_m > 6000.0) return 0;
        uint32_t cnt = displaced > 0 ? 0 : 1;
        if (!has_var) return cnt;
        int8_t spos[256];
        uint8_t stype[256];
        size_t ns = collect_sites(s, spos, stype);
        if (displaced > 0) for (size_t i = 0; i < ns; ++i) stype[i] = displaced_code(stype[i], displaced);
        for (size_t i = 0; i < ns; ++i) {
            double m1 = base_m + db.var_mod_mass[stype[i]];
            if (m1 >= 400.0 && m1 <= 6000.0) ++cnt;
        }
        if (max_var_mods >= 2 && ns <= 12) {
            for (size_t i = 0; i < ns; ++i) {
                double m1 = base_m + db.var_mod_mass[stype[i]];
                for (size_t j = i + 1; j < ns; ++j) {
                    double m2 = m1 + db.var_mod_mass[stype[j]];
                    if (m2 >= 400.0 && m2 <= 6000.0) ++cnt;
                }
            }
        }
        return cnt;
    };

    bool fix_nterm_decoy = false;
    bool fix_cterm_decoy = false;
    for (const auto& cv : cvar) {
        if (cv.site == 1 && !cv.res_mask[0]) fix_nterm_decoy = true;
        if (cv.site == 2 && !cv.res_mask[0]) fix_cterm_decoy = true;
    }
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1024)
#endif
    for (int32_t new_id = 0; new_id < n_u; ++new_id) {
        const auto seq = raw_at(static_cast<size_t>(new_id));
        char* target = db.seq_chars.data() + byte_offset[static_cast<size_t>(new_id)];
        std::memcpy(target, seq.data(), seq.size());
        const auto decoy = target + seq.size();
        bool ok = false;
        if (n_decoys_per_target == 0) {
            ok = true;
        } else {
            ok = detail::generate_paired_decoys_fast(
                seq, n_decoys_per_target, forbidden_il,
                decoy,
                fix_nterm_decoy, fix_cterm_decoy, enzyme_code,
                cached ? slice.attempts.data() + static_cast<size_t>(new_id) * static_cast<size_t>(n_decoys_per_target) : nullptr, replay, decoy_seed
            );
        }
        if (ok) {
            pair_ok[static_cast<size_t>(new_id)] = 1;
            double bm = compute_neutral_mass(seq, aa) + db.static_nterm_mass + db.static_cterm_mass;
            base_masses[static_cast<size_t>(new_id)] = bm;
            // Exact sum over target and every decoy so allocation never overflows or leaves phantom records
            size_t cnt_sum = count_forms(seq, bm, 0);
            const size_t slen = seq.size();
            const char* dec_base = decoy;
            for (int k = 0; k < n_decoys_per_target; ++k) {
                cnt_sum += count_forms(std::string_view(dec_base + static_cast<size_t>(k) * slen, slen), bm, 0);
                if (displaced_decoys) cnt_sum += count_forms(seq, bm, k + 1);
            }
            pf_counts[static_cast<size_t>(new_id)] = cnt_sum;
        }
    }

    forbidden_il.foreign.slots.reset();
    std::vector<detail::FlatILSet::Slot>().swap(forbidden_il.slots);
    if (cached && !replay) {
        created.ready = true;
        *cached = std::move(created);
        if (--index->remaining == 0) index->all = {};
    }
    const auto& targets = cached ? cached->windows : created.windows;

    // Assign consecutive pair and sequence ids in canonical peptide order.
    // Rejected permutations have no id. Their bytes are never referenced.
    db.families.reserve(n_uniq);
    std::vector<size_t> pf_offs;
    pf_offs.reserve(n_uniq);
    size_t cur_pf = 0;
    for (int32_t id = 0; id < n_u; ++id) {
        const size_t i = static_cast<size_t>(id);
        if (!pair_ok[i]) continue;
        const auto& pa = targets[i];
        db.families.push_back(DigestFamily{byte_offset[i], id, pa.length, pa.missed, pa.semi});
        pf_offs.push_back(cur_pf);
        cur_pf += pf_counts[i];
    }
    // Sequence indices and search results address the digest with int32s.
    constexpr auto max_index = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (db.families.size() > max_index / group_sz || cur_pf > max_index)
        throw std::overflow_error("digest exceeds int32 indexing; use more shards");
    db.n_pairs = static_cast<int32_t>(db.families.size());
    std::vector<uint64_t>().swap(byte_offset);
    std::vector<uint8_t>().swap(pair_ok);
    std::vector<uint32_t>().swap(pf_counts);

    struct Entry {
        double neutral_mass;
        FormKey key;
    };
    // Without variable sites or displaced decoys all members occupy one consecutive run in the
    // sorted index: mass is shared and the secondary key is sequence id.
    const size_t repeat = (has_var || displaced_decoys) ? 1 : group_sz;
    const size_t n_sort = cur_pf / repeat;
    std::vector<Entry> entries(n_sort);
    auto emit_into = [&](int32_t slot, std::string_view s, double base_m, int shift, size_t& wp) {
        if (base_m < 400.0 || base_m > 6000.0) return;
        Entry pf{base_m, FormKey{slot}};
        if (shift == 0) entries[wp++] = pf;
        if (!has_var) return;
        int8_t spos[256];
        uint8_t stype[256];
        const size_t ns = collect_sites(s, spos, stype);
        if (shift) for (size_t i = 0; i < ns; ++i) stype[i] = displaced_code(stype[i], shift);
        for (size_t i = 0; i < ns; ++i) {
            Entry p1 = pf;
            p1.key.mod_pos[0] = spos[i];
            p1.key.mod_type[0] = stype[i];
            p1.neutral_mass = base_m + db.var_mod_mass[stype[i]];
            if (p1.neutral_mass >= 400.0 && p1.neutral_mass <= 6000.0) entries[wp++] = p1;
        }
        if (max_var_mods >= 2 && ns <= 12) {
            for (size_t i = 0; i < ns; ++i) {
                for (size_t j = i + 1; j < ns; ++j) {
                    Entry p2 = pf;
                    p2.key.mod_pos[0] = spos[i];
                    p2.key.mod_type[0] = stype[i];
                    p2.key.mod_pos[1] = spos[j];
                    p2.key.mod_type[1] = stype[j];
                    p2.neutral_mass = base_m + db.var_mod_mass[stype[i]] + db.var_mod_mass[stype[j]];
                    if (p2.neutral_mass >= 400.0 && p2.neutral_mass <= 6000.0) entries[wp++] = p2;
                }
            }
        }
    };

#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int32_t pid = 0; pid < db.n_pairs; ++pid) {
        const size_t i = static_cast<size_t>(pid);
        const auto& f = db.families[i];
        const double base = base_masses[static_cast<size_t>(f.original)];
        size_t wp = pf_offs[i] / repeat;
        for (size_t j = 0; j < group_sz; j += repeat) {
            int32_t seq_idx = static_cast<int32_t>(i * group_sz + j);
            emit_into(seq_idx, db.seq_view(seq_idx), base, 0, wp);
            if (displaced_decoys && j != 0)
                emit_into(seq_idx, db.seq_view(static_cast<int32_t>(i * group_sz)), base, static_cast<int>(j), wp);
        }
    }
    std::vector<size_t>().swap(pf_offs);
    std::vector<double>().swap(base_masses);

    // Competition slot orders pairs first, then ranks within a pair, exactly as
    // the expanded representation does.
    auto pf_cmp = [](const Entry& a, const Entry& b) {
        if (a.neutral_mass != b.neutral_mass) return a.neutral_mass < b.neutral_mass;
        if (a.key.rank_slot != b.key.rank_slot) return a.key.rank_slot < b.key.rank_slot;
        if (a.key.count() != b.key.count()) return a.key.count() < b.key.count();
        if (a.key.mod_pos[0] != b.key.mod_pos[0]) return a.key.mod_pos[0] < b.key.mod_pos[0];
        if (a.key.mod_pos[1] != b.key.mod_pos[1]) return a.key.mod_pos[1] < b.key.mod_pos[1];
        if (a.key.mod_type[0] != b.key.mod_type[0]) return a.key.mod_type[0] < b.key.mod_type[0];
        return a.key.mod_type[1] < b.key.mod_type[1];
    };
    constexpr int N_MB = 512;
    auto mass_bin = [](double m) -> int {
        int b = static_cast<int>((m - 400.0) * (static_cast<double>(N_MB) / 5601.0));
        if (b < 0) return 0;
        if (b >= N_MB) return N_MB - 1;
        return b;
    };
    if (n_sort > 65536 && nt > 1) {
        std::vector<size_t> tl_bcnt(static_cast<size_t>(nt) * N_MB, 0);
        const size_t chunk = (n_sort + static_cast<size_t>(nt) - 1) / static_cast<size_t>(nt);
#ifdef _OPENMP
        #pragma omp parallel for num_threads(nt) schedule(static)
#endif
        for (int tid = 0; tid < nt; ++tid) {
            size_t lo = static_cast<size_t>(tid) * chunk;
            size_t hi = std::min(n_sort, lo + chunk);
            size_t* cnt = tl_bcnt.data() + static_cast<size_t>(tid) * N_MB;
            for (size_t i = lo; i < hi; ++i) ++cnt[static_cast<size_t>(mass_bin(entries[i].neutral_mass))];
        }
        std::vector<size_t> boff(N_MB + 1, 0);
        std::vector<size_t> tl_bpos(static_cast<size_t>(nt) * N_MB, 0);
        size_t run_off = 0;
        for (int b = 0; b < N_MB; ++b) {
            boff[static_cast<size_t>(b)] = run_off;
            for (int t = 0; t < nt; ++t) {
                tl_bpos[static_cast<size_t>(t) * N_MB + static_cast<size_t>(b)] = run_off;
                run_off += tl_bcnt[static_cast<size_t>(t) * N_MB + static_cast<size_t>(b)];
            }
        }
        boff[N_MB] = run_off;
        std::vector<Entry> sorted_pf(n_sort);
#ifdef _OPENMP
        #pragma omp parallel for num_threads(nt) schedule(static)
#endif
        for (int tid = 0; tid < nt; ++tid) {
            size_t lo = static_cast<size_t>(tid) * chunk;
            size_t hi = std::min(n_sort, lo + chunk);
            size_t* pos = tl_bpos.data() + static_cast<size_t>(tid) * N_MB;
            for (size_t i = lo; i < hi; ++i) {
                int b = mass_bin(entries[i].neutral_mass);
                sorted_pf[pos[static_cast<size_t>(b)]++] = entries[i];
            }
        }
        entries.swap(sorted_pf);
        sorted_pf.clear();
        sorted_pf.shrink_to_fit();
#ifdef _OPENMP
        #pragma omp parallel for num_threads(nt) schedule(dynamic, 4)
#endif
        for (int b = 0; b < N_MB; ++b) {
            size_t lo = boff[static_cast<size_t>(b)];
            size_t hi = boff[static_cast<size_t>(b + 1)];
            if (hi - lo > 1) {
                std::sort(entries.begin() + static_cast<std::ptrdiff_t>(lo),
                          entries.begin() + static_cast<std::ptrdiff_t>(hi), pf_cmp);
            }
        }
    } else {
        std::sort(entries.begin(), entries.end(), pf_cmp);
    }

    // Split the sorted entries into aligned mass and variant columns.
    db.sorted_masses.resize(cur_pf);
    db.forms.resize(cur_pf);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (size_t i = 0; i < n_sort; ++i) {
        for (size_t j = 0; j < repeat; ++j) {
            const size_t dst = i * repeat + j;
            db.sorted_masses[dst] = entries[i].neutral_mass;
            db.forms[dst] = entries[i].key;
            db.forms[dst].rank_slot += static_cast<int32_t>(j);
        }
    }

    // Coarse 1-Da index into sorted_masses for fast range bracketing
    const size_t n_mbins = static_cast<size_t>(DigestDB::MASS_BIN_HI - DigestDB::MASS_BIN_LO);
    db.mass_bin_off.resize(n_mbins + 1, static_cast<int64_t>(cur_pf));
    size_t mp_cur = 0;
    for (size_t b = 0; b <= n_mbins; ++b) {
        double edge = static_cast<double>(DigestDB::MASS_BIN_LO + static_cast<int>(b));
        while (mp_cur < cur_pf && db.sorted_masses[mp_cur] < edge) ++mp_cur;
        db.mass_bin_off[b] = static_cast<int64_t>(mp_cur);
    }
    return db;
}


// Retention coefficients of the residues in the order ACDEFGHIKLMNPQRSTVWY.
inline constexpr std::array<double, 20> kRetentionCoefficient = {
    0.8, -0.8, -0.5, 0.0, 10.5, -0.9, -1.3, 8.4, -1.9, 9.6,
    5.8, -1.2, 0.2, -0.9, -1.3, -0.8, 0.4, 5.0, 11.0, 4.0
};

// Retention coefficients of the first and of the last `kEnds` residues (from the outside in); NaN beyond the peptide.
inline constexpr int kEnds = 8;
inline void terminal_hydrophobicity(const std::vector<std::string>& seqs, float* out) {
    static const std::array<float, 128> of = [] {
        std::array<float, 128> t{};
        const char* order = "ACDEFGHIKLMNPQRSTVWY";
        for (size_t i = 0; i < 20; ++i) t[static_cast<size_t>(order[i])] = static_cast<float>(kRetentionCoefficient[i]);
        return t;
    }();
    std::fill(out, out + seqs.size() * 2 * static_cast<size_t>(kEnds), std::numeric_limits<float>::quiet_NaN());
    for (size_t i = 0; i < seqs.size(); ++i) {
        float* row = out + i * 2 * static_cast<size_t>(kEnds);
        const std::string& s = seqs[i];
        for (size_t k = 0; k < std::min(s.size(), static_cast<size_t>(kEnds)); ++k) {
            row[k] = of[static_cast<size_t>(s[k]) & 127U];
            row[static_cast<size_t>(kEnds) + k] = of[static_cast<size_t>(s[s.size() - 1 - k]) & 127U];
        }
    }
}

// Compute 257 sequence-only retention-time features per peptide (row-major float64):
//   [0..20)    AA counts
//   [20..40)   AA counts / sqrt(L)
//   [40..60)   AA counts / log(L + 2)
//   [60..80)   AA fractions (count / L)
//   [80..200)  N-term (0,1,2) and C-term (-3,-2,-1) one-hot (6 * 20)
//   [200..205) 5-bin positional Krokhin hydrophobicity sum
//   [205..241) 6x6 hydrophobicity-class dipeptide counts
//   [241..257) 16 global length, hydrophobicity, and amphipathic helical-moment terms
inline void featurize_peptides_rt_seq(const std::vector<std::string>& seqs, double* out, int n_threads = 0) {
    static const std::array<int8_t, 128> lut = []() {
        std::array<int8_t, 128> t{};
        t.fill(-1);
        const char* ord = "ACDEFGHIKLMNPQRSTVWY";
        for (int i = 0; i < 20; ++i) t[static_cast<unsigned char>(ord[i])] = static_cast<int8_t>(i);
        return t;
    }();
    static constexpr double rc_vec[20] = {
        0.8, -0.8, -0.5, 0.0, 10.5, -0.9, -1.3, 8.4, -1.9, 9.6,
        5.8, -1.2, 0.2, -0.9, -1.3, -0.8, 0.4, 5.0, 11.0, 4.0
    };
    static constexpr double kd_vec[20] = {
        1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
        1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3
    };
    // 6 hydrophobicity classes: 0=VLIM, 1=FWY, 2=AGPST, 3=NQC, 4=DE, 5=KRH
    static constexpr int8_t hcls[20] = {
        2, 3, 4, 4, 1, 2, 5, 0, 5, 0,
        0, 3, 2, 3, 5, 2, 2, 0, 1, 1
    };
    static constexpr int FEAT_DIM = 257;
    static constexpr double ANG_STEP = 100.0 * 3.14159265358979323846 / 180.0;
    static const std::array<double, 128> cos_tbl = []() {
        std::array<double, 128> t{};
        for (size_t j = 0; j < 128; ++j) t[j] = std::cos(static_cast<double>(j) * ANG_STEP);
        return t;
    }();
    static const std::array<double, 128> sin_tbl = []() {
        std::array<double, 128> t{};
        for (size_t j = 0; j < 128; ++j) t[j] = std::sin(static_cast<double>(j) * ANG_STEP);
        return t;
    }();
    const size_t n = seqs.size();
    std::memset(out, 0, n * FEAT_DIM * sizeof(double));
#ifdef _OPENMP
    int nt = (n >= 256) ? (n_threads > 0 ? n_threads : omp_get_max_threads()) : 1;
    #pragma omp parallel num_threads(nt) if(nt > 1)
#else
    (void)n_threads;
#endif
    {
    int8_t arr_buf[128];
    std::vector<int8_t> arr_heap;
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (size_t i = 0; i < n; ++i) {
        const std::string& s = seqs[i];
        const size_t L = s.size();
        if (L == 0) continue;
        int8_t* arr = arr_buf;
        if (L > 128) { arr_heap.resize(L); arr = arr_heap.data(); }
        size_t m = 0;
        for (size_t j = 0; j < L; ++j) {
            unsigned char c = static_cast<unsigned char>(s[j]);
            if (c < 128 && lut[c] >= 0) arr[m++] = lut[c];
        }
        if (m == 0) continue;
        double* row = out + i * FEAT_DIM;
        double cnt[20] = {};
        double s_rc = 0.0, s_kd = 0.0, s_pos = 0.0, s_neg = 0.0;
        double c_sum = 0.0, sn_sum = 0.0, b_sum = 0.0, adj_rc = 0.0;
        double prev_rc = 0.0;
        for (size_t j = 0; j < m; ++j) {
            int a = arr[j];
            cnt[a] += 1.0;
            double r = rc_vec[a];
            s_rc += r;
            s_kd += kd_vec[a];
            if (r > 0.0) s_pos += r;
            else if (r < 0.0) s_neg += r;
            if (j < 128) {
                c_sum += r * cos_tbl[j];
                sn_sum += r * sin_tbl[j];
            } else {
                double ang = static_cast<double>(j) * ANG_STEP;
                c_sum += r * std::cos(ang);
                sn_sum += r * std::sin(ang);
            }
            b_sum += ((j & 1) == 0) ? r : -r;
            if (j > 0) {
                adj_rc += prev_rc * r;
                row[205 + hcls[arr[j - 1]] * 6 + hcls[a]] += 1.0;
            }
            prev_rc = r;
        }
        double dm = static_cast<double>(m);
        double sq_m = std::sqrt(dm);
        double lg_m = std::log(dm + 2.0);
        double inv_L = 1.0 / dm;
        double inv_sq = 1.0 / sq_m;
        double inv_lg = 1.0 / lg_m;
        for (int a = 0; a < 20; ++a) {
            double v = cnt[a];
            row[a] = v;
            row[20 + a] = v * inv_sq;
            row[40 + a] = v * inv_lg;
            row[60 + a] = v * inv_L;
        }
        row[80 + arr[0]] = 1.0;
        row[100 + arr[std::min<size_t>(1, m - 1)]] = 1.0;
        row[120 + arr[std::min<size_t>(2, m - 1)]] = 1.0;
        row[140 + arr[(m >= 3) ? (m - 3) : 0]] = 1.0;
        row[160 + arr[(m >= 2) ? (m - 2) : 0]] = 1.0;
        row[180 + arr[m - 1]] = 1.0;
        for (int b = 0; b < 5; ++b) {
            size_t j0 = (static_cast<size_t>(b) * m) / 5;
            size_t j1 = std::max(j0 + 1, (static_cast<size_t>(b + 1) * m) / 5);
            double ps = 0.0;
            for (size_t j = j0; j < j1; ++j) ps += rc_vec[arr[j]];
            row[200 + b] = ps;
        }
        double hm_a = std::hypot(c_sum, sn_sum);
        row[241] = dm;
        row[242] = std::log(dm);
        row[243] = sq_m;
        row[244] = inv_L;
        row[245] = s_rc;
        row[246] = s_kd;
        row[247] = s_rc * inv_sq;
        row[248] = s_rc * inv_lg;
        row[249] = std::log1p(std::max(0.0, s_rc));
        row[250] = s_pos;
        row[251] = s_neg;
        row[252] = hm_a;
        row[253] = hm_a * inv_sq;
        row[254] = std::abs(b_sum);
        row[255] = adj_rc;
        row[256] = adj_rc * inv_L;
    }
    }
}

} // namespace cupella

#pragma once
// Protein groups: the fewest proteins that explain the observed peptides, and the evidence each group has.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

// Which proteins each peptide occurs in, with everything the grouping needs to know about both.
struct PeptideProteinMap {
    int64_t n_peptides = 0;
    int32_t n_proteins = 0;
    const int64_t* offset = nullptr;        // peptide p occurs in protein[offset[p]] ... protein[offset[p + 1] - 1]
    const int32_t* protein = nullptr;
    const double* weight = nullptr;         // probability that the peptide is in the sample
    const uint64_t* protein_hash = nullptr; // settles ties without reference to the order of the FASTA file
    const int32_t* name_rank = nullptr;     // position of the protein in the sorted list of names
};

struct ProteinGroups {
    std::vector<int32_t> member;            // proteins of all groups, by name within a group
    std::vector<int64_t> offset{0};
    std::vector<int32_t> group_of;          // per peptide; -1: not observed
    inline int32_t size() const noexcept { return static_cast<int32_t>(offset.size()) - 1; }
};

// Peptides one residue apart. An observed peptide that differs in one residue from a likelier one with a higher score is
// explained as well by an unsearched modification of that one, and then also counts for its proteins.
// `sequence[i]` belongs to peptide observed[i]; an empty one takes no part. Returns the sorted proteins of every observed
// peptide that gains any, and an empty list for the others.
inline std::vector<std::vector<int32_t>> proteins_of_neighbours(const PeptideProteinMap& map, const std::vector<int32_t>& observed, const std::vector<std::string>& sequence,
                                                                const double* best_score, [[maybe_unused]] int n_threads) {
    // Hash of a sequence without one place; equal hashes are only candidates, the residues decide.
    constexpr uint64_t kBase = 0x100000001B3ULL;
    const auto each_place = [](const std::string& s, const auto& visit) {
        uint64_t whole = s.size(), power = kBase;
        for (unsigned char c : s) { whole += c * power; power *= kBase; }
        power = kBase;
        for (size_t i = 0; i < s.size(); ++i, power *= kBase) {
            uint64_t h = whole - static_cast<unsigned char>(s[i]) * power + 256 * power;
            h = (h ^ (h >> 31)) * 0x9E3779B97F4A7C15ULL;
            visit(h ^ (h >> 29), i);
        }
    };
    struct Entry { uint64_t hash; int32_t row; };
    size_t n_entries = 0;
    const auto likely = [&](size_t r) { return !(map.weight[observed[r]] < 0.5); };
    for (size_t r = 0; r < observed.size(); ++r) if (likely(r)) n_entries += sequence[r].size();
    size_t slots = 16;
    while (slots < 2 * n_entries) slots *= 2;
    std::vector<Entry> table(slots, Entry{0, -1});
    for (size_t r = 0; r < observed.size(); ++r) {
        if (!likely(r)) continue;
        each_place(sequence[r], [&](uint64_t hash, size_t) {
            size_t at = static_cast<size_t>(hash) & (slots - 1);
            while (table[at].row >= 0) at = (at + 1) & (slots - 1);
            table[at] = {hash, static_cast<int32_t>(r)};
        });
    }
    std::vector<std::vector<int32_t>> out(observed.size());
#ifdef _OPENMP
    #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(dynamic, 1024)
#endif
    for (int64_t q = 0; q < static_cast<int64_t>(observed.size()); ++q) {
        const size_t r = static_cast<size_t>(q);
        const std::string& s = sequence[r];
        const int64_t own = map.offset[observed[r]], own_end = map.offset[observed[r] + 1];
        std::vector<int32_t>& all = out[r];
        each_place(s, [&](uint64_t hash, size_t i) {
            for (size_t at = static_cast<size_t>(hash) & (slots - 1); table[at].row >= 0; at = (at + 1) & (slots - 1)) {
                const size_t o = static_cast<size_t>(table[at].row);
                if (table[at].hash != hash || o == r || !(best_score[observed[o]] > best_score[observed[r]])) continue;
                const std::string& t = sequence[o];
                if (t.size() != s.size() || t.compare(0, i, s, 0, i) != 0 || t.compare(i + 1, std::string::npos, s, i + 1, std::string::npos) != 0) continue;
                all.insert(all.end(), map.protein + map.offset[observed[o]], map.protein + map.offset[observed[o] + 1]);
            }
        });
        if (all.empty()) continue;
        all.insert(all.end(), map.protein + own, map.protein + own_end);
        std::sort(all.begin(), all.end());
        all.erase(std::unique(all.begin(), all.end()), all.end());
        if (static_cast<int64_t>(all.size()) <= own_end - own) all.clear();
    }
    return out;
}

namespace protein_detail {

// Six decimals as decimal notation rounds them. Weights reach their group along different orders of subtraction;
// rounding makes equal sums compare equal.
inline double round6(double x) noexcept {
    const double y = x * 1e6, r = std::nearbyint(y);
    if (std::abs(y) < 1e12 && std::abs(std::abs(y - r) - 0.5) > 1e-3) return r / 1e6;
    std::array<char, 400> s{};
    std::snprintf(s.data(), s.size(), "%.6f", x);
    return std::strtod(s.data(), nullptr);
}

// Lists of integers per key, filled in order.
struct Lists {
    std::vector<int64_t> offset;
    std::vector<int32_t> value;
    template <class Visit>                  // visit(emit) calls emit(key, value) for every entry, the same way twice
    Lists(int64_t keys, const Visit& visit) : offset(static_cast<size_t>(keys) + 1, 0) {
        visit([&](int64_t k, int32_t) { ++offset[static_cast<size_t>(k) + 1]; });
        for (size_t k = 1; k < offset.size(); ++k) offset[k] += offset[k - 1];
        value.resize(static_cast<size_t>(offset.back()));
        std::vector<int64_t> at(offset.begin(), offset.end() - 1);
        visit([&](int64_t k, int32_t v) { value[static_cast<size_t>(at[static_cast<size_t>(k)]++)] = v; });
    }
    inline const int32_t* begin(int64_t k) const noexcept { return value.data() + offset[static_cast<size_t>(k)]; }
    inline const int32_t* end(int64_t k) const noexcept { return value.data() + offset[static_cast<size_t>(k) + 1]; }
};

struct Candidate {
    double weight;
    int32_t count;
    uint64_t hash;
    int32_t name;
    int32_t set;
};
struct Worse {
    inline bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        if (a.weight != b.weight) return a.weight < b.weight;
        if (a.count != b.count) return a.count < b.count;
        if (a.hash != b.hash) return a.hash > b.hash;
        if (a.name != b.name) return a.name > b.name;
        return a.set > b.set;
    }
};

// Greedy weighted cover of `peptides` (ascending). Proteins with the same observed peptides form one group. The
// group that explains the largest weight comes first, then the one that explains most of the rest, and so on.
// Proteins for which `taken` is set take no part.
inline void cover(const PeptideProteinMap& map, const std::vector<int32_t>& peptides, const std::vector<uint8_t>& taken, bool weight_needed, ProteinGroups& out) {
    if (peptides.empty()) return;
    Lists peptides_of(map.n_proteins, [&](const auto& emit) {
        for (int32_t p : peptides)
            for (int64_t q = map.offset[p]; q < map.offset[p + 1]; ++q)
                if (taken[static_cast<size_t>(map.protein[q])] == 0) emit(map.protein[q], p);
    });
    // `peptides` ascends, so duplicate (peptide, protein) links are consecutive per protein; collapse them once so
    // indistinguishable proteins merge and set-cover weights never double-count or retain phantom residuals.
    {
        int64_t write = 0;
        for (int32_t r = 0; r < map.n_proteins; ++r) {
            const int64_t a = peptides_of.offset[static_cast<size_t>(r)];
            const int64_t b = peptides_of.offset[static_cast<size_t>(r) + 1];
            peptides_of.offset[static_cast<size_t>(r)] = write;
            int32_t prev = -1;
            for (int64_t k = a; k < b; ++k) {
                const int32_t v = peptides_of.value[static_cast<size_t>(k)];
                if (k == a || v != prev) {
                    peptides_of.value[static_cast<size_t>(write++)] = v;
                    prev = v;
                }
            }
        }
        peptides_of.offset[static_cast<size_t>(map.n_proteins)] = write;
        peptides_of.value.resize(static_cast<size_t>(write));
    }

    // Sets of indistinguishable proteins.
    std::unordered_multimap<uint64_t, int32_t> known;
    std::vector<int32_t> set_of(static_cast<size_t>(map.n_proteins), -1), first;
    for (int32_t r = 0; r < map.n_proteins; ++r) {
        const int32_t *a = peptides_of.begin(r), *b = peptides_of.end(r);
        if (a == b) continue;
        uint64_t key = 0xCBF29CE484222325ULL;
        for (const int32_t* p = a; p != b; ++p) key = (key ^ static_cast<uint64_t>(*p)) * 0x9E3779B97F4A7C15ULL ^ (key >> 29);
        const auto range = known.equal_range(key);
        for (auto it = range.first; it != range.second; ++it) {
            const int32_t f = first[static_cast<size_t>(it->second)];
            if (std::equal(a, b, peptides_of.begin(f), peptides_of.end(f))) { set_of[static_cast<size_t>(r)] = it->second; break; }
        }
        if (set_of[static_cast<size_t>(r)] >= 0) continue;
        set_of[static_cast<size_t>(r)] = static_cast<int32_t>(first.size());
        known.emplace(key, static_cast<int32_t>(first.size()));
        first.push_back(r);
    }
    const int32_t n_sets = static_cast<int32_t>(first.size());
    Lists members(n_sets, [&](const auto& emit) {
        for (int32_t r = 0; r < map.n_proteins; ++r) if (set_of[static_cast<size_t>(r)] >= 0) emit(set_of[static_cast<size_t>(r)], r);
    });
    std::vector<double> weight(static_cast<size_t>(n_sets), 0.0);
    std::vector<int32_t> count(static_cast<size_t>(n_sets), 0);
    for (int32_t s = 0; s < n_sets; ++s) {
        std::sort(members.value.begin() + members.offset[static_cast<size_t>(s)], members.value.begin() + members.offset[static_cast<size_t>(s) + 1],
                  [&](int32_t a, int32_t b) { return map.name_rank[a] < map.name_rank[b]; });
        const int32_t *a = peptides_of.begin(first[static_cast<size_t>(s)]), *b = peptides_of.end(first[static_cast<size_t>(s)]);
        for (const int32_t* p = a; p != b; ++p) {
            weight[static_cast<size_t>(s)] += map.weight[*p];
            count[static_cast<size_t>(s)] += p == a || *p != p[-1];
        }
    }
    const Lists sets_of(map.n_peptides, [&](const auto& emit) {
        for (int32_t s = 0; s < n_sets; ++s) {
            const int32_t *a = peptides_of.begin(first[static_cast<size_t>(s)]), *b = peptides_of.end(first[static_cast<size_t>(s)]);
            for (const int32_t* p = a; p != b; ++p) if (p == a || *p != p[-1]) emit(*p, s);
        }
    });

    const auto candidate = [&](int32_t s) {
        const int32_t lead = *members.begin(s);
        return Candidate{round6(weight[static_cast<size_t>(s)]), count[static_cast<size_t>(s)], map.protein_hash[lead], map.name_rank[lead], s};
    };
    std::vector<Candidate> start;
    start.reserve(static_cast<size_t>(n_sets));
    for (int32_t s = 0; s < n_sets; ++s) start.push_back(candidate(s));
    std::priority_queue<Candidate, std::vector<Candidate>, Worse> queue(Worse{}, std::move(start));
    std::vector<uint8_t> used(static_cast<size_t>(n_sets), 0);
    size_t open = peptides.size();
    while (!queue.empty() && open > 0) {
        const Candidate top = queue.top();
        queue.pop();
        const size_t s = static_cast<size_t>(top.set);
        if (used[s] != 0) continue;
        const Candidate now = candidate(top.set);
        if (now.count <= 0 || (weight_needed && now.weight <= 0.0)) continue;
        if (now.weight != top.weight || now.count != top.count) { queue.push(now); continue; }
        used[s] = 1;
        const int32_t group = out.size();
        out.member.insert(out.member.end(), members.begin(top.set), members.end(top.set));
        out.offset.push_back(static_cast<int64_t>(out.member.size()));
        const int32_t *a = peptides_of.begin(first[s]), *b = peptides_of.end(first[s]);
        for (const int32_t* p = a; p != b; ++p) {
            if (out.group_of[static_cast<size_t>(*p)] >= 0) continue;
            out.group_of[static_cast<size_t>(*p)] = group;
            --open;
            for (const int32_t* o = sets_of.begin(*p); o != sets_of.end(*p); ++o) {
                if (used[static_cast<size_t>(*o)] != 0) continue;
                weight[static_cast<size_t>(*o)] -= map.weight[*p];
                --count[static_cast<size_t>(*o)];
            }
        }
    }
}

} // namespace protein_detail

// Groups for all `observed` peptides (ascending, each in at least one protein). Peptides that are more likely right
// than wrong decide which proteins are needed. The others join a protein that is there already, or are covered last.
inline ProteinGroups infer_protein_groups(const PeptideProteinMap& map, const std::vector<int32_t>& observed) {
    ProteinGroups out;
    out.group_of.assign(static_cast<size_t>(map.n_peptides), -1);
    std::vector<uint8_t> taken(static_cast<size_t>(map.n_proteins), 0);
    std::vector<int32_t> likely, rest;
    for (int32_t p : observed) if (map.weight[p] >= 0.5) likely.push_back(p);
    protein_detail::cover(map, likely, taken, true, out);
    std::vector<int32_t> group_of_protein(static_cast<size_t>(map.n_proteins), -1);
    for (int32_t g = 0; g < out.size(); ++g)
        for (int64_t k = out.offset[static_cast<size_t>(g)]; k < out.offset[static_cast<size_t>(g) + 1]; ++k) {
            group_of_protein[static_cast<size_t>(out.member[static_cast<size_t>(k)])] = g;
            taken[static_cast<size_t>(out.member[static_cast<size_t>(k)])] = 1;
        }
    for (int32_t p : observed) {
        if (out.group_of[static_cast<size_t>(p)] >= 0) continue;
        int32_t best = -1;
        for (int64_t q = map.offset[p]; q < map.offset[p + 1]; ++q) {
            const int32_t g = group_of_protein[static_cast<size_t>(map.protein[q])];
            if (g >= 0 && (best < 0 || g < best)) best = g;
        }
        if (best >= 0) out.group_of[static_cast<size_t>(p)] = best;
        else rest.push_back(p);
    }
    protein_detail::cover(map, rest, taken, false, out);
    return out;
}

// One row per group and member of the target-decoy family that has at least one observed peptide.
struct GroupEvidence {
    std::vector<int32_t> group, rank, n_observed, n_peptides;
    std::vector<double> score;
};

// Evidence of every group and decoy rank from its peptides. Rows (peptide, rank) are sorted; `bayes_factor` may be
// null, then the best peptide counts. Otherwise the score is the log marginal likelihood ratio
//   log int_0^1 prod_i [(1 - t) + t BF_i] dt,
// where t is the share of the group's peptides that are detectable and an unobserved one contributes (1 - t).
// Peptides more likely right than wrong are used where a group has any, for the target and its decoys alike.
template <size_t Nodes>
inline GroupEvidence protein_group_evidence(const ProteinGroups& groups, const double* weight, int64_t n_rows, const int32_t* peptide, const int32_t* rank, const double* score,
                                            const double* bayes_factor, int n_decoys, const std::array<double, Nodes>& node, const std::array<double, Nodes>& node_weight,
                                            [[maybe_unused]] int n_threads) {
    const int64_t n_pep = static_cast<int64_t>(groups.group_of.size());
    std::vector<int64_t> row(static_cast<size_t>(n_pep) + 1, 0);
    for (int64_t i = 0; i < n_rows; ++i) ++row[static_cast<size_t>(peptide[i]) + 1];
    for (size_t p = 1; p < row.size(); ++p) row[p] += row[p - 1];
    const protein_detail::Lists peptides_of(groups.size(), [&](const auto& emit) {
        for (int64_t p = 0; p < n_pep; ++p) if (groups.group_of[static_cast<size_t>(p)] >= 0) emit(groups.group_of[static_cast<size_t>(p)], static_cast<int32_t>(p));
    });
    const int ranks = n_decoys + 1;
    const size_t cells = static_cast<size_t>(groups.size()) * static_cast<size_t>(ranks);
    std::vector<double> value(cells, 0.0);
    std::vector<int32_t> seen(cells, 0);
    std::array<double, Nodes> log_weight{}, log_absent{};
    for (size_t k = 0; k < Nodes; ++k) { log_weight[k] = std::log(node_weight[k]); log_absent[k] = std::log(1.0 - node[k]); }
#ifdef _OPENMP
    #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(dynamic, 64)
#endif
    for (int32_t g = 0; g < groups.size(); ++g) {
        const int32_t *a = peptides_of.begin(g), *b = peptides_of.end(g);
        const bool any_likely = std::any_of(a, b, [&](int32_t p) { return weight[p] >= 0.5; });
        for (int r = 0; r < ranks; ++r) {
            std::array<double, Nodes> ll = log_weight;
            double best = -std::numeric_limits<double>::infinity();
            int used = 0, found = 0;
            for (const int32_t* p = a; p != b; ++p) {
                if (any_likely && weight[*p] < 0.5) continue;
                ++used;
                int64_t at = -1;
                for (int64_t i = row[static_cast<size_t>(*p)]; i < row[static_cast<size_t>(*p) + 1]; ++i) if (rank[i] == r) at = i;
                if (at < 0) continue;
                ++found;
                best = std::max(best, score[at]);
                if (bayes_factor != nullptr) for (size_t k = 0; k < Nodes; ++k) ll[k] += std::log((1.0 - node[k]) + node[k] * bayes_factor[at]);
            }
            const size_t cell = static_cast<size_t>(g) * static_cast<size_t>(ranks) + static_cast<size_t>(r);
            seen[cell] = found;
            if (found == 0) continue;
            value[cell] = best;
            if (bayes_factor == nullptr) continue;
            double highest = -std::numeric_limits<double>::infinity(), sum = 0.0;
            for (size_t k = 0; k < Nodes; ++k) { ll[k] += (used - found) * log_absent[k]; highest = std::max(highest, ll[k]); }
            for (size_t k = 0; k < Nodes; ++k) sum += std::exp(ll[k] - highest);
            value[cell] = highest + std::log(sum) + 1e-7 * best;
        }
    }
    GroupEvidence out;
    for (int32_t g = 0; g < groups.size(); ++g) {
        const int32_t n = static_cast<int32_t>(peptides_of.end(g) - peptides_of.begin(g));
        for (int r = 0; r < ranks; ++r) {
            const size_t cell = static_cast<size_t>(g) * static_cast<size_t>(ranks) + static_cast<size_t>(r);
            if (seen[cell] == 0) continue;
            out.group.push_back(g); out.rank.push_back(r); out.n_observed.push_back(seen[cell]); out.n_peptides.push_back(n);
            out.score.push_back(value[cell]);
        }
    }
    return out;
}

} // namespace cupella

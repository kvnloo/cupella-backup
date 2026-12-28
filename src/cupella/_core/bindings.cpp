#include <pybind11/numpy.h>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "mzml_reader.hpp"
#include "tims_reader.hpp"
#include "chemistry.hpp"
#include "analytical_library.hpp"
#include "dda_core.hpp"
#include "boosting.hpp"
#include "elution.hpp"
#include "mass_errors.hpp"
#include "rt_net.hpp"
#include "spectrum_model.hpp"
#include "site_model.hpp"
#include "relatives.hpp"
#include "text_core.hpp"
#include "prior_core.hpp"
#include "runs_core.hpp"
#include "survey_core.hpp"
#include "protein_core.hpp"
#include "unmix.hpp"
#include "target_law.hpp"
#include "isobaric.hpp"
#include "dia_core.hpp"
#include "evidence_core.hpp"
#include "hgb_core.hpp"
#include "ptm_core.hpp"
#include "lib_core.hpp"
#include <cstring>
#include <cctype>
#include <deque>
#include <charconv>
#include <cerrno>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#ifdef __unix__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
using namespace cupella;

template <typename T> using ArrC = py::array_t<T, py::array::c_style | py::array::forcecast>;
struct HgbMat { const float *xb, *xd; int64_t d_b, d_d, n_rows; };

static HgbMat validate_hgb_matrices(const ArrC<float>& X_base, const ArrC<float>& X_dyn, const char* fn) {
    if (X_base.ndim() != 2) throw std::invalid_argument(std::string(fn) + ": X_base must be 2D");
    const int64_t n_rows = static_cast<int64_t>(X_base.shape(0)), d_b = static_cast<int64_t>(X_base.shape(1));
    int64_t d_d = 0;
    if (X_dyn.ndim() == 2) {
        d_d = static_cast<int64_t>(X_dyn.shape(1));
        if (d_d > 0 && static_cast<int64_t>(X_dyn.shape(0)) != n_rows)
            throw std::invalid_argument(std::string(fn) + ": X_dyn row count must match X_base");
    } else if (!(X_dyn.ndim() == 1 && X_dyn.size() == 0)) {
        throw std::invalid_argument(std::string(fn) + ": X_dyn must be 2D or empty");
    }
    return {(d_b > 0) ? X_base.data() : nullptr, (d_d > 0) ? X_dyn.data() : nullptr, d_b, d_d, n_rows};
}

static void validate_hgb_row_idx(const ArrC<int32_t>& idx, int64_t n_rows, bool i32_len, const char* name, const char* fn) {
    if (idx.ndim() != 1) throw std::invalid_argument(std::string(fn) + ": " + name + " must be 1D");
    const int64_t n = static_cast<int64_t>(idx.size());
    if (i32_len && n > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument(std::string(fn) + ": " + name + " exceeds int32 length");
    const int32_t* p = idx.data();
    for (int64_t i = 0; i < n; ++i)
        if (p[i] < 0 || static_cast<int64_t>(p[i]) >= n_rows)
            throw std::invalid_argument(std::string(fn) + ": " + name + " row index out of bounds");
}

static void validate_hgb_1d_len(const py::array& a, int64_t expected, const char* name, const char* fn) {
    if (a.ndim() != 1 || static_cast<int64_t>(a.size()) != expected)
        throw std::invalid_argument(std::string(fn) + ": " + name + " must be 1D with matching length");
}

static void validate_hgb_trees(
    const ArrC<int32_t>& tree_off, const ArrC<int32_t>& feat_idx, const ArrC<double>& thresh,
    const ArrC<double>& value, const ArrC<int32_t>& left, const ArrC<int32_t>& right,
    const ArrC<uint8_t>& is_leaf, const ArrC<uint8_t>& miss_left, int64_t d_tot, const char* fn
) {
    if (tree_off.ndim() != 1 || tree_off.size() < 1)
        throw std::invalid_argument(std::string(fn) + ": tree_off must be a non-empty 1D array");
    const int64_t n_nodes = static_cast<int64_t>(feat_idx.size());
    validate_hgb_1d_len(feat_idx, n_nodes, "feat_idx", fn);
    validate_hgb_1d_len(thresh, n_nodes, "thresh", fn);
    validate_hgb_1d_len(value, n_nodes, "value", fn);
    validate_hgb_1d_len(left, n_nodes, "left", fn);
    validate_hgb_1d_len(right, n_nodes, "right", fn);
    validate_hgb_1d_len(is_leaf, n_nodes, "is_leaf", fn);
    validate_hgb_1d_len(miss_left, n_nodes, "miss_left", fn);
    const int32_t* toff = tree_off.data();
    const int64_t n_trees = static_cast<int64_t>(tree_off.size()) - 1;
    if (toff[0] != 0 || static_cast<int64_t>(toff[n_trees]) > n_nodes)
        throw std::invalid_argument(std::string(fn) + ": malformed tree_off bounds");
    const int32_t *fi = feat_idx.data(), *lf = left.data(), *rt = right.data();
    const uint8_t* il = is_leaf.data();
    for (int64_t t = 0; t < n_trees; ++t) {
        const int32_t base = toff[t], end = toff[t + 1];
        if (end <= base || static_cast<int64_t>(end) > n_nodes)
            throw std::invalid_argument(std::string(fn) + ": tree_off must be strictly increasing within node arrays");
        const int32_t tlen = end - base;
        bool preorder = true;
        for (int32_t u = 0; u < tlen; ++u) {
            if (il[base + u] != 0) continue;
            const int32_t f = fi[base + u], lc = lf[base + u], rc = rt[base + u];
            if (f < 0 || static_cast<int64_t>(f) >= d_tot)
                throw std::invalid_argument(std::string(fn) + ": internal node feat_idx out of bounds");
            if (lc < 0 || lc >= tlen || rc < 0 || rc >= tlen)
                throw std::invalid_argument(std::string(fn) + ": internal node child index out of bounds");
            if (lc <= u || rc <= u) preorder = false;
        }
        if (!preorder) {
            std::vector<uint8_t> color(static_cast<size_t>(tlen), 0);
            std::vector<std::pair<int32_t, uint8_t>> stk;
            stk.reserve(static_cast<size_t>(tlen));
            stk.emplace_back(0, uint8_t{0});
            color[0] = 1;
            while (!stk.empty()) {
                const int32_t u = stk.back().first;
                const uint8_t st = stk.back().second;
                if (il[base + u] != 0 || st == 2) { color[static_cast<size_t>(u)] = 2; stk.pop_back(); continue; }
                stk.back().second = static_cast<uint8_t>(st + 1);
                const int32_t nxt = (st == 0) ? lf[base + u] : rt[base + u];
                if (color[static_cast<size_t>(nxt)] == 1)
                    throw std::invalid_argument(std::string(fn) + ": cycle detected in tree topology");
                if (color[static_cast<size_t>(nxt)] == 0) { color[static_cast<size_t>(nxt)] = 1; stk.emplace_back(nxt, uint8_t{0}); }
            }
        }
    }
}

template <typename T>
static py::array_t<T> vec_to_np(const std::vector<T>& v) {
    py::array_t<T> arr(static_cast<py::ssize_t>(v.size()));
    if (!v.empty()) {
        std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(T));
    }
    return arr;
}

static py::dict run_to_dict(const SpectraRun& r) {
    py::dict d;
    d["n_spectra"] = r.n_spectra;
    d["offsets"] = vec_to_np(r.offsets);
    d["mz"] = vec_to_np(r.mz);
    d["intensity"] = vec_to_np(r.intensity);
    d["scan_num"] = vec_to_np(r.scan_num);
    d["ms_level"] = vec_to_np(r.ms_level);
    d["rt_min"] = vec_to_np(r.rt_min);
    d["precursor_mz"] = vec_to_np(r.precursor_mz);
    d["iso_target"] = vec_to_np(r.iso_target);
    d["iso_lower"] = vec_to_np(r.iso_lower);
    d["iso_upper"] = vec_to_np(r.iso_upper);
    d["precursor_charge"] = vec_to_np(r.precursor_charge);
    d["parent_spec_idx"] = vec_to_np(r.parent_spec_idx);
    d["faims_cv"] = vec_to_np(r.faims_cv);
    return d;
}

static SpectraRun build_run_from_arrays(
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> offsets,
    py::array_t<double, py::array::c_style | py::array::forcecast> mz,
    py::array_t<float, py::array::c_style | py::array::forcecast> intensity,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> scan_num,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> ms_level,
    py::array_t<float, py::array::c_style | py::array::forcecast> rt_min,
    py::array_t<double, py::array::c_style | py::array::forcecast> precursor_mz,
    py::array_t<double, py::array::c_style | py::array::forcecast> iso_lower,
    py::array_t<double, py::array::c_style | py::array::forcecast> iso_upper,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> precursor_charge,
    std::optional<py::array_t<int32_t, py::array::c_style | py::array::forcecast>> parent_spec_idx = std::nullopt,
    std::optional<py::array_t<float, py::array::c_style | py::array::forcecast>> faims_cv = std::nullopt
) {
    SpectraRun r;
    r.n_spectra = static_cast<int64_t>(ms_level.size());
    if (offsets.size() != r.n_spectra + 1) throw std::runtime_error("offsets length must equal n_spectra + 1");
    r.offsets.assign(offsets.data(), offsets.data() + offsets.size());
    r.mz.assign(mz.data(), mz.data() + mz.size());
    r.intensity.assign(intensity.data(), intensity.data() + intensity.size());
    for (int64_t s = 0; s < r.n_spectra; ++s) {
        const int64_t lo = r.offsets[static_cast<size_t>(s)];
        const int64_t hi = r.offsets[static_cast<size_t>(s + 1)];
        bool sorted = true;
        for (int64_t k = lo + 1; k < hi; ++k) {
            if (r.mz[static_cast<size_t>(k)] < r.mz[static_cast<size_t>(k - 1)]) { sorted = false; break; }
        }
        if (!sorted) {
            std::vector<int64_t> ord(static_cast<size_t>(hi - lo));
            std::iota(ord.begin(), ord.end(), lo);
            std::sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) {
                return r.mz[static_cast<size_t>(a)] < r.mz[static_cast<size_t>(b)];
            });
            std::vector<double> tmz(ord.size());
            std::vector<float> tin(ord.size());
            for (size_t k = 0; k < ord.size(); ++k) {
                tmz[k] = r.mz[static_cast<size_t>(ord[k])];
                tin[k] = r.intensity[static_cast<size_t>(ord[k])];
            }
            std::copy(tmz.begin(), tmz.end(), r.mz.begin() + lo);
            std::copy(tin.begin(), tin.end(), r.intensity.begin() + lo);
        }
    }
    r.scan_num.assign(scan_num.data(), scan_num.data() + scan_num.size());
    r.ms_level.assign(ms_level.data(), ms_level.data() + ms_level.size());
    r.rt_min.assign(rt_min.data(), rt_min.data() + rt_min.size());
    r.precursor_mz.assign(precursor_mz.data(), precursor_mz.data() + precursor_mz.size());
    r.iso_target.assign(r.n_spectra, 0.0);
    r.iso_lower.assign(iso_lower.data(), iso_lower.data() + iso_lower.size());
    r.iso_upper.assign(iso_upper.data(), iso_upper.data() + iso_upper.size());
    r.precursor_charge.assign(precursor_charge.data(), precursor_charge.data() + precursor_charge.size());
    if (parent_spec_idx.has_value()) {
        if (parent_spec_idx->size() != r.n_spectra) throw std::runtime_error("parent_spec_idx length must equal n_spectra");
        r.parent_spec_idx.assign(parent_spec_idx->data(), parent_spec_idx->data() + parent_spec_idx->size());
        for (int64_t s = 0; s < r.n_spectra; ++s) {
            int32_t p = r.parent_spec_idx[static_cast<size_t>(s)];
            if (p < 0 || static_cast<int64_t>(p) >= r.n_spectra || static_cast<int64_t>(p) == s) {
                r.parent_spec_idx[static_cast<size_t>(s)] = -1;
            }
        }
    } else {
        r.parent_spec_idx.assign(static_cast<size_t>(r.n_spectra), -1);
    }
    if (faims_cv.has_value() && faims_cv->size() > 0) {
        if (faims_cv->size() != r.n_spectra) throw std::runtime_error("faims_cv length must equal n_spectra");
        r.faims_cv.assign(faims_cv->data(), faims_cv->data() + faims_cv->size());
    }
    canonicalize_run_order(r);
    return r;
}

static py::dict hits_to_dict(const std::vector<PsmHit>& hits) {
    const size_t n = hits.size();
    py::array_t<int32_t> spec_idx(n), query_idx(n), scan_num(n), pf_idx(n), pair_id(n), decoy_rank(n), orig_pep_id(n), seq_idx(n);
    py::array_t<int8_t> mod_pos0(n), mod_pos1(n), charge(n), iso_err(n);
    py::array_t<uint8_t> mod_type0(n), mod_type1(n), n_mods(n), missed(n), semi(n), rank(n);
    py::array_t<float> rt_min(n);
    py::array_t<double> exp_mz(n), calc_mass(n), pre_ppm(n), pre_da(n);
    py::array_t<double> hyperscore(n), poisson_ll(n), xcorr(n), xcorr_z(n), delta_xcorr(n), nl_xcorr(n), comb_score(n), delta_next(n), delta_poisson(n);
    py::array_t<double> matched_int_frac(n), sqrt_cosine(n), series_cont(n), max_run(n);
    py::array_t<double> n_b(n), n_y(n), n_b2(n), n_y2(n), n_theo(n), frag_rms_err(n), frag_mass_ll(n), frag_med_ppm(n), frag_med_da(n), frag_mad_ppm(n), frag_mad_da(n);
    py::array_t<double> ms1_iso_cos(n), ms1_ppm(n), ms1_log_int(n), ms1_apex_dt(n);
    py::array_t<double> spec_cand_count(n), spec_score_mean(n), spec_score_std(n), spec_score_max2(n);

    for (size_t i = 0; i < n; ++i) {
        const auto& h = hits[i];
        spec_idx.mutable_at(i) = h.spec_idx;
        query_idx.mutable_at(i) = h.query_idx;
        scan_num.mutable_at(i) = h.scan_num;
        pf_idx.mutable_at(i) = h.pf_idx;
        pair_id.mutable_at(i) = h.pair_id;
        decoy_rank.mutable_at(i) = h.decoy_rank;
        orig_pep_id.mutable_at(i) = h.orig_pep_id;
        seq_idx.mutable_at(i) = h.seq_idx;
        mod_pos0.mutable_at(i) = h.mod_pos[0];
        mod_pos1.mutable_at(i) = h.mod_pos[1];
        mod_type0.mutable_at(i) = h.mod_type[0];
        mod_type1.mutable_at(i) = h.mod_type[1];
        n_mods.mutable_at(i) = h.n_mods;
        missed.mutable_at(i) = h.missed;
        semi.mutable_at(i) = h.semi;
        charge.mutable_at(i) = h.charge;
        iso_err.mutable_at(i) = h.isotope_err;
        rank.mutable_at(i) = h.rank;
        rt_min.mutable_at(i) = h.rt_min;
        exp_mz.mutable_at(i) = h.exp_mz;
        calc_mass.mutable_at(i) = h.calc_mass;
        pre_ppm.mutable_at(i) = h.pre_ppm;
        pre_da.mutable_at(i) = h.pre_da;
        hyperscore.mutable_at(i) = h.hyperscore;
        poisson_ll.mutable_at(i) = h.poisson_ll;
        xcorr.mutable_at(i) = h.xcorr;
        xcorr_z.mutable_at(i) = h.xcorr_z;
        delta_xcorr.mutable_at(i) = h.delta_xcorr;
        nl_xcorr.mutable_at(i) = h.nl_xcorr;
        comb_score.mutable_at(i) = h.comb_score;
        delta_next.mutable_at(i) = h.delta_next;
        delta_poisson.mutable_at(i) = h.delta_poisson;
        matched_int_frac.mutable_at(i) = h.matched_int_frac;
        sqrt_cosine.mutable_at(i) = h.sqrt_cosine;
        series_cont.mutable_at(i) = h.series_cont;
        max_run.mutable_at(i) = h.max_run;
        n_b.mutable_at(i) = h.n_b;
        n_y.mutable_at(i) = h.n_y;
        n_b2.mutable_at(i) = h.n_b2;
        n_y2.mutable_at(i) = h.n_y2;
        n_theo.mutable_at(i) = h.n_theo;
        frag_rms_err.mutable_at(i) = h.frag_rms_err;
        frag_mass_ll.mutable_at(i) = h.frag_mass_ll;
        frag_med_ppm.mutable_at(i) = h.frag_med_ppm;
        frag_mad_ppm.mutable_at(i) = h.frag_mad_ppm;
        frag_med_da.mutable_at(i) = h.frag_med_da;
        frag_mad_da.mutable_at(i) = h.frag_mad_da;
        ms1_iso_cos.mutable_at(i) = h.ms1_iso_cos;
        ms1_ppm.mutable_at(i) = h.ms1_ppm;
        ms1_log_int.mutable_at(i) = h.ms1_log_int;
        ms1_apex_dt.mutable_at(i) = h.ms1_apex_dt;
        spec_cand_count.mutable_at(i) = h.spec_cand_count;
        spec_score_mean.mutable_at(i) = h.spec_score_mean;
        spec_score_std.mutable_at(i) = h.spec_score_std;
        spec_score_max2.mutable_at(i) = h.spec_score_max2;
    }
    py::dict d;
    d["spec_idx"] = spec_idx; d["query_idx"] = query_idx; d["scan_num"] = scan_num; d["pf_idx"] = pf_idx;
    d["pair_id"] = pair_id; d["decoy_rank"] = decoy_rank; d["orig_pep_id"] = orig_pep_id;
    d["seq_idx"] = seq_idx; d["mod_pos0"] = mod_pos0; d["mod_pos1"] = mod_pos1;
    d["mod_type0"] = mod_type0; d["mod_type1"] = mod_type1; d["n_mods"] = n_mods;
    d["missed"] = missed; d["semi"] = semi; d["charge"] = charge; d["isotope_err"] = iso_err;
    d["rank"] = rank; d["rt_min"] = rt_min; d["exp_mz"] = exp_mz; d["calc_mass"] = calc_mass;
    d["pre_ppm"] = pre_ppm; d["pre_da"] = pre_da; d["hyperscore"] = hyperscore;
    d["poisson_ll"] = poisson_ll; d["xcorr"] = xcorr; d["xcorr_z"] = xcorr_z;
    d["delta_xcorr"] = delta_xcorr; d["nl_xcorr"] = nl_xcorr; d["comb_score"] = comb_score;
    d["delta_next"] = delta_next; d["delta_poisson"] = delta_poisson;
    d["matched_int_frac"] = matched_int_frac; d["sqrt_cosine"] = sqrt_cosine;
    d["series_cont"] = series_cont; d["max_run"] = max_run;
    d["n_b"] = n_b; d["n_y"] = n_y; d["n_b2"] = n_b2; d["n_y2"] = n_y2; d["n_theo"] = n_theo;
    d["frag_rms_err"] = frag_rms_err; d["frag_mass_ll"] = frag_mass_ll;
    d["frag_med_ppm"] = frag_med_ppm; d["frag_mad_ppm"] = frag_mad_ppm; d["frag_med_da"] = frag_med_da; d["frag_mad_da"] = frag_mad_da;
    d["ms1_iso_cos"] = ms1_iso_cos; d["ms1_ppm"] = ms1_ppm; d["ms1_log_int"] = ms1_log_int; d["ms1_apex_dt"] = ms1_apex_dt;
    d["spec_cand_count"] = spec_cand_count; d["spec_score_mean"] = spec_score_mean;
    d["spec_score_std"] = spec_score_std; d["spec_score_max2"] = spec_score_max2;
    return d;
}

static py::dict dia_hits_to_dict(const std::vector<DiaPeakHit>& hits) {
    const size_t n = hits.size();
    const py::ssize_t sn = static_cast<py::ssize_t>(n);
    py::array_t<int32_t> prec_idx(sn), peak_rank(sn), apex_scan_idx(sn);
    py::array_t<float> rt_apex(sn), fwhm_scans(sn);
    py::array_t<uint8_t> is_staggered(sn);
    auto mkd = [&]() { return py::array_t<double>(sn); };
    auto lib_cos = mkd(), lib_nsa = mkd(), lib_cos_demux = mkd(), lib_cos_lin_demux = mkd();
    auto lib_cos_log_demux = mkd(), lib_pearson_demux = mkd(), lib_cos_no_top1 = mkd();
    auto lib_cos_clipped = mkd(), lib_spearman = mkd(), lib_cos_coel = mkd();
    auto n_frag_matched = mkd(), n_frag_demux = mkd(), n_frag_apex_both = mkd(), frac_frag_demux = mkd();
    auto matched_lib_frac_raw = mkd(), matched_lib_frac_demux = mkd(), n_top3_demux = mkd(), top_frag_rank_match = mkd();
    auto stag_area_ratio = mkd(), stag_med_ratio = mkd(), stag_spec_cos = mkd();
    auto stag_log_ratio_mad = mkd(), stag_trace_corr = mkd(), stag_demux_frac = mkd();
    auto coelute_med = mkd(), coelute_mean = mkd(), coel_p_wmean = mkd(), coel_p_med = mkd();
    auto coel_p_top3 = mkd(), coel_p_raw_wmean = mkd(), coel_gauss_corr = mkd(), coel_peak_sym = mkd();
    auto apex_snr = mkd(), frag_bg_snr = mkd(), delta_apex_sm = mkd();
    auto poisson_ll = mkd(), idf_ll_raw = mkd(), idf_ll_demux = mkd(), idf_ll_w = mkd();
    auto frag_rms_err = mkd(), frag_w_abs_ppm = mkd(), frag_med_ppm = mkd(), frag_mad_ppm = mkd(), frag_ppm_trace_std = mkd();
    auto ms1_iso_cos = mkd(), ms1_ms2_coelute = mkd(), ms1_iso_coelute = mkd(), ms1_m1_frac = mkd();
    auto ms1_ppm = mkd(), ms1_area = mkd(), ms1_bg_snr = mkd(), xic_area = mkd(), rank_score = mkd();
    auto xby_n_hit = mkd(), xby_frac = mkd(), xby_n_both = mkd(), xby_idf_ll = mkd(), xby_hyperscore = mkd(), xby_series_cont = mkd();
    auto xby_coel_p = mkd(), xby_gauss_corr = mkd(), xby_ppm_rms = mkd(), xby_int_frac = mkd();
    auto lib_int_frac = mkd(), lib_log_ratio_mad = mkd(), frag_rt_disp = mkd(), ms1_ms2_rt_diff = mkd(), ms1_ms2_area_ratio = mkd();
    auto nnls_frac = mkd(), nnls_cos = mkd(), nnls_interf_frac = mkd(), nnls_r2_gain = mkd(), nnls_n_comp = mkd();
    py::array_t<double> frag_areas({sn, py::ssize_t(12)});

    int32_t* p_pi = prec_idx.mutable_data(); int32_t* p_pr = peak_rank.mutable_data(); int32_t* p_as = apex_scan_idx.mutable_data();
    float* p_rt = rt_apex.mutable_data(); float* p_fw = fwhm_scans.mutable_data();
    uint8_t* p_is = is_staggered.mutable_data();
    double* p_fa = frag_areas.mutable_data();

#define P(name) double* p_##name = name.mutable_data()
    P(lib_cos); P(lib_nsa); P(lib_cos_demux); P(lib_cos_lin_demux);
    P(lib_cos_log_demux); P(lib_pearson_demux); P(lib_cos_no_top1);
    P(lib_cos_clipped); P(lib_spearman); P(lib_cos_coel);
    P(n_frag_matched); P(n_frag_demux); P(n_frag_apex_both); P(frac_frag_demux);
    P(matched_lib_frac_raw); P(matched_lib_frac_demux); P(n_top3_demux); P(top_frag_rank_match);
    P(stag_area_ratio); P(stag_med_ratio); P(stag_spec_cos);
    P(stag_log_ratio_mad); P(stag_trace_corr); P(stag_demux_frac);
    P(coelute_med); P(coelute_mean); P(coel_p_wmean); P(coel_p_med);
    P(coel_p_top3); P(coel_p_raw_wmean); P(coel_gauss_corr); P(coel_peak_sym);
    P(apex_snr); P(frag_bg_snr); P(delta_apex_sm);
    P(poisson_ll); P(idf_ll_raw); P(idf_ll_demux); P(idf_ll_w);
    P(frag_rms_err); P(frag_w_abs_ppm); P(frag_med_ppm); P(frag_mad_ppm); P(frag_ppm_trace_std);
    P(ms1_iso_cos); P(ms1_ms2_coelute); P(ms1_iso_coelute); P(ms1_m1_frac);
    P(ms1_ppm); P(ms1_area); P(ms1_bg_snr); P(xic_area); P(rank_score);
    P(xby_n_hit); P(xby_frac); P(xby_n_both); P(xby_idf_ll); P(xby_hyperscore); P(xby_series_cont);
    P(xby_coel_p); P(xby_gauss_corr); P(xby_ppm_rms); P(xby_int_frac);
    P(lib_int_frac); P(lib_log_ratio_mad); P(frag_rt_disp); P(ms1_ms2_rt_diff); P(ms1_ms2_area_ratio);
    P(nnls_frac); P(nnls_cos); P(nnls_interf_frac); P(nnls_r2_gain); P(nnls_n_comp);
#undef P

    for (size_t i = 0; i < n; ++i) {
        const auto& h = hits[i];
        p_pi[i] = h.prec_idx; p_pr[i] = h.peak_rank; p_as[i] = h.apex_scan_idx;
        p_rt[i] = h.rt_apex; p_fw[i] = h.fwhm_scans; p_is[i] = h.is_staggered;
#define C(name) p_##name[i] = h.name
        C(lib_cos); C(lib_nsa); C(lib_cos_demux); C(lib_cos_lin_demux);
        C(lib_cos_log_demux); C(lib_pearson_demux); C(lib_cos_no_top1);
        C(lib_cos_clipped); C(lib_spearman); C(lib_cos_coel);
        C(n_frag_matched); C(n_frag_demux); C(n_frag_apex_both); C(frac_frag_demux);
        C(matched_lib_frac_raw); C(matched_lib_frac_demux); C(n_top3_demux); C(top_frag_rank_match);
        C(stag_area_ratio); C(stag_med_ratio); C(stag_spec_cos);
        C(stag_log_ratio_mad); C(stag_trace_corr); C(stag_demux_frac);
        C(coelute_med); C(coelute_mean); C(coel_p_wmean); C(coel_p_med);
        C(coel_p_top3); C(coel_p_raw_wmean); C(coel_gauss_corr); C(coel_peak_sym);
        C(apex_snr); C(frag_bg_snr); C(delta_apex_sm);
        C(poisson_ll); C(idf_ll_raw); C(idf_ll_demux); C(idf_ll_w);
        C(frag_rms_err); C(frag_w_abs_ppm); C(frag_med_ppm); C(frag_mad_ppm); C(frag_ppm_trace_std);
        C(ms1_iso_cos); C(ms1_ms2_coelute); C(ms1_iso_coelute); C(ms1_m1_frac);
        C(ms1_ppm); C(ms1_area); C(ms1_bg_snr); C(xic_area); C(rank_score);
        C(xby_n_hit); C(xby_frac); C(xby_n_both); C(xby_idf_ll); C(xby_hyperscore); C(xby_series_cont);
        C(xby_coel_p); C(xby_gauss_corr); C(xby_ppm_rms); C(xby_int_frac);
        C(lib_int_frac); C(lib_log_ratio_mad); C(frag_rt_disp); C(ms1_ms2_rt_diff); C(ms1_ms2_area_ratio);
        C(nnls_frac); C(nnls_cos); C(nnls_interf_frac); C(nnls_r2_gain); C(nnls_n_comp);
#undef C
        for (int fi = 0; fi < 12; ++fi) p_fa[i * 12 + fi] = static_cast<double>(h.frag_areas[fi]);
    }
    py::dict d;
    d["prec_idx"] = prec_idx; d["peak_rank"] = peak_rank; d["apex_scan_idx"] = apex_scan_idx;
    d["rt_apex"] = rt_apex; d["fwhm_scans"] = fwhm_scans; d["is_staggered"] = is_staggered;
#define S(name) d[#name] = name
    S(lib_cos); S(lib_nsa); S(lib_cos_demux); S(lib_cos_lin_demux);
    S(lib_cos_log_demux); S(lib_pearson_demux); S(lib_cos_no_top1);
    S(lib_cos_clipped); S(lib_spearman); S(lib_cos_coel);
    S(n_frag_matched); S(n_frag_demux); S(n_frag_apex_both); S(frac_frag_demux);
    S(matched_lib_frac_raw); S(matched_lib_frac_demux); S(n_top3_demux); S(top_frag_rank_match);
    S(stag_area_ratio); S(stag_med_ratio); S(stag_spec_cos);
    S(stag_log_ratio_mad); S(stag_trace_corr); S(stag_demux_frac);
    S(coelute_med); S(coelute_mean); S(coel_p_wmean); S(coel_p_med);
    S(coel_p_top3); S(coel_p_raw_wmean); S(coel_gauss_corr); S(coel_peak_sym);
    S(apex_snr); S(frag_bg_snr); S(delta_apex_sm);
    S(poisson_ll); S(idf_ll_raw); S(idf_ll_demux); S(idf_ll_w);
    S(frag_rms_err); S(frag_w_abs_ppm); S(frag_med_ppm); S(frag_mad_ppm); S(frag_ppm_trace_std);
    S(ms1_iso_cos); S(ms1_ms2_coelute); S(ms1_iso_coelute); S(ms1_m1_frac);
    S(ms1_ppm); S(ms1_area); S(ms1_bg_snr); S(xic_area); S(rank_score);
    S(xby_n_hit); S(xby_frac); S(xby_n_both); S(xby_idf_ll); S(xby_hyperscore); S(xby_series_cont);
    S(xby_coel_p); S(xby_gauss_corr); S(xby_ppm_rms); S(xby_int_frac);
    S(lib_int_frac); S(lib_log_ratio_mad); S(frag_rt_disp); S(ms1_ms2_rt_diff); S(ms1_ms2_area_ratio);
    S(nnls_frac); S(nnls_cos); S(nnls_interf_frac); S(nnls_r2_gain); S(nnls_n_comp);
#undef S
    d["frag_areas"] = frag_areas;
    return d;
}

static const char* kDiaPackedFeatNames[] = {
    "lib_cos", "lib_nsa", "lib_cos_demux", "lib_cos_lin_demux",
    "lib_cos_log_demux", "lib_pearson_demux", "lib_cos_no_top1",
    "lib_cos_clipped", "lib_spearman", "lib_cos_coel",
    "n_frag_matched", "n_frag_demux", "n_frag_apex_both", "frac_frag_demux",
    "matched_lib_frac_raw", "matched_lib_frac_demux", "n_top3_demux", "top_frag_rank_match",
    "stag_area_ratio", "stag_med_ratio", "stag_spec_cos",
    "stag_log_ratio_mad", "stag_trace_corr", "stag_demux_frac",
    "coelute_med", "coelute_mean", "coel_p_wmean", "coel_p_med",
    "coel_p_top3", "coel_p_raw_wmean", "coel_gauss_corr", "coel_peak_sym",
    "apex_snr", "frag_bg_snr", "delta_apex_sm",
    "poisson_ll", "idf_ll_raw", "idf_ll_demux", "idf_ll_w",
    "frag_rms_err", "frag_w_abs_ppm", "frag_abs_med_ppm", "frag_norm_mad_ppm", "frag_ppm_trace_std",
    "ms1_iso_cos", "ms1_ms2_coelute", "ms1_iso_coelute", "ms1_m1_frac",
    "abs_ms1_z", "ms1_bg_snr", "log_xic_area", "log_ms1_area",
    "xby_n_hit", "xby_frac", "xby_n_both", "xby_idf_ll", "xby_hyperscore", "xby_series_cont",
    "xby_coel_p", "xby_gauss_corr", "xby_ppm_rms", "xby_int_frac",
    "lib_int_frac", "lib_log_ratio_mad", "frag_rt_disp", "ms1_ms2_rt_diff", "ms1_ms2_area_ratio",
    "nnls_frac", "nnls_cos", "nnls_interf_frac", "nnls_r2_gain", "nnls_n_comp",
    "all_lib_cos_demux", "all_lib_cos_lin_demux", "all_lib_cos_log_demux",
    "all_n_matched", "all_n_demux", "all_matched_lib_frac_demux",
    "all_idf_dem", "all_idf_w", "all_coel_p_wmean", "all_frag_bg_snr", "all_w_abs_ppm",
    "sec_n_demux", "sec_n_both", "sec_idf_dem", "sec_idf_w", "sec_coel_p", "sec_w_abs_ppm",
    "ms1_ppm_trace_std", "ms1_iso_m1_err", "ms1_m0_frac_scans", "ms1_m1_frac_scans", "coel_apex_spec_cos",
    "comp_n_unshared", "comp_frac_unshared", "comp_n_shared_stronger", "comp_score_gap",
    "frag_mass_ll", "all_frag_mass_ll", "frag_tight_frac",
    "rdev_max_exc", "rdev_min_def", "rdev_frac_exc2", "rdev_skew",
    "sa_gap", "sa_is_dom", "sa_log_cnt"
};
static constexpr py::ssize_t kDiaPackedNFeat = 108;
static_assert(sizeof(kDiaPackedFeatNames) / sizeof(kDiaPackedFeatNames[0]) == kDiaPackedNFeat, "feat count mismatch");
static_assert(kDiaPackedNFeat == kDiaPackedNFeatCore, "core feat count mismatch");


static py::dict packed_chunks_to_dict(std::vector<PackedDiaHits>& chunks, int n_threads) {
    const size_t ns = chunks.size();
    std::vector<size_t> off(ns + 1, 0);
    for (size_t i = 0; i < ns; ++i) off[i + 1] = off[i] + chunks[i].n;
    const size_t tot = off[ns];
    const py::ssize_t sn = static_cast<py::ssize_t>(tot);
    py::array_t<int32_t> prec_idx(sn), peak_rank(sn), apex_scan_idx(sn);
    py::array_t<float> rt_apex(sn), fwhm_scans(sn);
    py::array_t<uint8_t> is_staggered(sn);
    py::array_t<double> rank_score(sn);
    py::array_t<float> frag_med_ppm(sn), frag_mad_ppm(sn), ms1_ppm(sn), ms1_area(sn), xic_area(sn);
    py::array_t<float> frag_areas({sn, py::ssize_t(12)});
    py::array_t<float> X_base({sn, kDiaPackedNFeat});
    std::vector<float> mobility;
    for (const PackedDiaHits& c : chunks) mobility.insert(mobility.end(), c.mobility.begin(), c.mobility.end());

    if (tot > 0) {
        int32_t* p_pi = prec_idx.mutable_data();
        int32_t* p_pr = peak_rank.mutable_data();
        int32_t* p_as = apex_scan_idx.mutable_data();
        float* p_rt = rt_apex.mutable_data();
        float* p_fw = fwhm_scans.mutable_data();
        uint8_t* p_is = is_staggered.mutable_data();
        double* p_rs = rank_score.mutable_data();
        float* p_fmp = frag_med_ppm.mutable_data();
        float* p_fma = frag_mad_ppm.mutable_data();
        float* p_mp = ms1_ppm.mutable_data();
        float* p_ma = ms1_area.mutable_data();
        float* p_xa = xic_area.mutable_data();
        float* p_fa = frag_areas.mutable_data();
            float* p_X = X_base.mutable_data();
        const size_t nf_col = static_cast<size_t>(kDiaPackedNFeat);
        int nt = n_threads;
#ifdef _OPENMP
        if (nt <= 0) nt = omp_get_max_threads();
        #pragma omp parallel for num_threads(nt) schedule(dynamic, 1) if(nt > 1 && tot >= 32768)
#else
        (void)n_threads; (void)nt;
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(ns); ++ii) {
            size_t i = static_cast<size_t>(ii);
            auto& c = chunks[i];
            if (c.n == 0) continue;
            size_t o = off[i];
            std::memcpy(p_pi + o, c.prec_idx.data(), c.n * sizeof(int32_t));
            std::memcpy(p_pr + o, c.peak_rank.data(), c.n * sizeof(int32_t));
            std::memcpy(p_as + o, c.apex_scan_idx.data(), c.n * sizeof(int32_t));
            std::memcpy(p_rt + o, c.rt_apex.data(), c.n * sizeof(float));
            std::memcpy(p_fw + o, c.fwhm_scans.data(), c.n * sizeof(float));
            std::memcpy(p_is + o, c.is_staggered.data(), c.n * sizeof(uint8_t));
            std::memcpy(p_rs + o, c.rank_score.data(), c.n * sizeof(double));
            std::memcpy(p_fmp + o, c.frag_med_ppm.data(), c.n * sizeof(float));
            std::memcpy(p_fma + o, c.frag_mad_ppm.data(), c.n * sizeof(float));
            std::memcpy(p_mp + o, c.ms1_ppm.data(), c.n * sizeof(float));
            std::memcpy(p_ma + o, c.ms1_area.data(), c.n * sizeof(float));
            std::memcpy(p_xa + o, c.xic_area.data(), c.n * sizeof(float));
            std::memcpy(p_fa + o * 12, c.frag_areas.data(), c.n * 12 * sizeof(float));
            std::memcpy(p_X + o * nf_col, c.X_base.data(), c.n * nf_col * sizeof(float));
            // Offsets are fixed; this worker has finished the only read of its chunk.
            c = PackedDiaHits{};
        }
    }
    py::dict d;
    d["prec_idx"] = prec_idx; d["peak_rank"] = peak_rank; d["apex_scan_idx"] = apex_scan_idx;
    d["rt_apex"] = rt_apex; d["fwhm_scans"] = fwhm_scans; d["is_staggered"] = is_staggered;
    d["rank_score"] = rank_score;
    d["frag_med_ppm"] = frag_med_ppm; d["frag_mad_ppm"] = frag_mad_ppm;
    d["ms1_ppm"] = ms1_ppm; d["ms1_area"] = ms1_area; d["xic_area"] = xic_area;
    d["frag_areas"] = frag_areas;
    d["X_base"] = X_base;
    if (!mobility.empty()) {
        d["mobility"] = vec_to_np(mobility).attr("reshape")(sn, 3);
        std::vector<int32_t> strip;
        for (size_t i = 0; i < ns; ++i) strip.insert(strip.end(), off[i + 1] - off[i], static_cast<int32_t>(i));
        d["strip"] = vec_to_np(strip);
    }
    return d;
}

namespace {
#ifdef __unix__

inline std::string_view trim_sv(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

inline bool parse_double_sv(std::string_view sv, double& out) noexcept {
    sv = trim_sv(sv);
    if (sv.empty()) return false;
    const char* b = sv.data();
    const char* e = b + sv.size();
    auto r = std::from_chars(b, e, out);
    return (r.ec == std::errc() && r.ptr == e && std::isfinite(out));
}

inline bool parse_int_sv(std::string_view sv, int32_t& out) noexcept {
    sv = trim_sv(sv);
    if (sv.empty()) return false;
    const char* b = sv.data();
    const char* e = b + sv.size();
    constexpr int64_t kI32Min = static_cast<int64_t>(std::numeric_limits<int32_t>::min());
    constexpr int64_t kI32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    int64_t v = 0;
    auto r = std::from_chars(b, e, v);
    if (r.ec == std::errc() && r.ptr == e) {
        if (v < kI32Min || v > kI32Max) return false;
        out = static_cast<int32_t>(v);
        return true;
    }
    double dv = 0.0;
    auto r2 = std::from_chars(b, e, dv);
    if (r2.ec == std::errc() && r2.ptr == e && std::isfinite(dv) && std::floor(dv) == dv) {
        if (dv < static_cast<double>(kI32Min) || dv > static_cast<double>(kI32Max)) return false;
        out = static_cast<int32_t>(dv);
        return true;
    }
    return false;
}

inline std::string strip_mod_seq_sv(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    int b_depth = 0, p_depth = 0;
    for (char c : sv) {
        if (c == '[') { ++b_depth; continue; }
        if (c == ']' && b_depth > 0) { --b_depth; continue; }
        if (c == '(') { ++p_depth; continue; }
        if (c == ')' && p_depth > 0) { --p_depth; continue; }
        if (b_depth > 0 || p_depth > 0 || c == '_') continue;
        out.push_back(c);
    }
    return out;
}

struct SvChargeKey {
    std::string_view mseq;
    int32_t z;
    bool operator==(const SvChargeKey& o) const noexcept { return z == o.z && mseq == o.mseq; }
};

struct SvChargeHash {
    size_t operator()(const SvChargeKey& k) const noexcept {
        size_t h = std::hash<std::string_view>{}(k.mseq);
        return h ^ (static_cast<size_t>(k.z) * 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
    }
};

struct ParsedFrag {
    double fmz;
    double fint_sort;
    uint8_t ftype;
    int16_t fnum;
    uint8_t fz;
};

struct ParsedRun {
    std::string_view mseq;
    std::string_view strip;
    std::string_view prot;
    double pmz = 0.0;
    double irt = 0.0;
    double mob = std::numeric_limits<double>::quiet_NaN();
    int32_t z = 0;
    bool has_strip = false;
    bool has_prot = false;
    size_t frag_start = 0;
    size_t frag_count = 0;
    uint16_t chunk_id = 0;
    bool sorted = true;
};

struct MmapGuard {
    const char* ptr = nullptr;
    size_t len = 0;
    int fd = -1;
    void unmap() noexcept {
        if (ptr && len > 0) { ::munmap(const_cast<char*>(ptr), len); ptr = nullptr; }
    }
    ~MmapGuard() {
        unmap();
        if (fd >= 0) ::close(fd);
    }
};
#endif

// Pure C++20 mmap parallel TSV library loader + decoy expansion.
// Returns py::none() when file contains quotes or unexpected formatting so Python falls back cleanly.
static py::object load_tsv_library_mmap_cpp(
    const std::string& path,
    int n_decoys_per_target,
    int max_frags_per_prec,
    int n_threads,
    uint64_t decoy_seed = 0ULL
) {
#ifndef __unix__
    (void)decoy_seed; (void)path; (void)n_decoys_per_target; (void)max_frags_per_prec; (void)n_threads;
    return py::none();
#else
    MmapGuard mg;
    mg.fd = ::open(path.c_str(), O_RDONLY);
    if (mg.fd < 0) throw std::runtime_error("Spectral library not found: " + path);
    struct stat st{};
    if (::fstat(mg.fd, &st) != 0) throw std::runtime_error("Cannot stat spectral library: " + path);
    mg.len = static_cast<size_t>(st.st_size);
    if (mg.len == 0) return py::none();
    void* mp = ::mmap(nullptr, mg.len, PROT_READ, MAP_PRIVATE, mg.fd, 0);
    if (mp == MAP_FAILED) return py::none();
    mg.ptr = static_cast<const char*>(mp);
    ::madvise(mp, mg.len, MADV_SEQUENTIAL);

    // Quick header parse
    const char* data = mg.ptr;
    const size_t fsize = mg.len;
    size_t h_end = 0;
    while (h_end < fsize && data[h_end] != '\n') ++h_end;
    std::string_view hdr(data, h_end);
    if (!hdr.empty() && hdr.back() == '\r') hdr.remove_suffix(1);
    if (hdr.find('"') != std::string_view::npos) return py::none();

    std::unordered_map<std::string, int> col_map;
    std::vector<std::string> hdr_cols;
    {
        size_t pos = 0;
        int ci = 0;
        while (true) {
            size_t tab = hdr.find('\t', pos);
            std::string_view tok = (tab == std::string_view::npos) ? hdr.substr(pos) : hdr.substr(pos, tab - pos);
            std::string orig(tok);
            std::string low = orig;
            for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            col_map[low] = ci; // keep LAST occurrence to match Python dict comprehension
            hdr_cols.push_back(std::move(orig));
            ++ci;
            if (tab == std::string_view::npos) break;
            pos = tab + 1;
        }
    }
    auto pick_opt = [&](std::initializer_list<const char*> opts) -> int {
        for (const char* o : opts) {
            auto it = col_map.find(o);
            if (it != col_map.end()) return it->second;
        }
        return -1;
    };
    const int c_pmz = pick_opt({"precursormz", "precursor_mz"});
    const int c_fmz = pick_opt({"productmz", "fragmentmz", "product_mz", "fragment_mz"});
    const int c_fint = pick_opt({"libraryintensity", "relativeintensity", "library_intensity", "fragment_intensity"});
    const int c_z = pick_opt({"precursorcharge", "precursor_charge", "charge"});
    const int c_mseq = pick_opt({"modifiedpeptidesequence", "modifiedpeptide", "modified.sequence", "modified_sequence", "peptidesequence", "sequence"});
    if (c_pmz < 0 || c_fmz < 0 || c_fint < 0 || c_z < 0 || c_mseq < 0) return py::none();
    const int c_strip = pick_opt({"strippedpeptide", "peptidesequence"});
    const int c_irt = pick_opt({"normalizedretentiontime", "tr_recalibrated", "irt", "rt"});
    const int c_prot = pick_opt({"proteinid", "proteinname", "protein.ids", "uniprotid", "proteins", "protein"});
    const int c_decoy = pick_opt({"decoy"});
    const int c_ftype = pick_opt({"fragmenttype", "fragmentiontype", "fragment_type"});
    const int c_fnum = pick_opt({"fragmentseriesnumber", "fragmentnumber", "fragment_number"});
    const int c_fz = pick_opt({"fragmentcharge", "fragment_charge"});
    const int c_mob = pick_opt({"precursorionmobility", "ionmobility", "ion_mobility", "mobility", "precursor_mobility"});
    int max_col = std::max({c_pmz, c_fmz, c_fint, c_z, c_mseq, c_strip, c_irt, c_prot, c_decoy, c_ftype, c_fnum, c_fz, c_mob});

    const size_t body_start = (h_end < fsize) ? (h_end + 1) : fsize;
    if (body_start >= fsize || max_frags_per_prec <= 0) {
        return py::none();
    }

    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    (void)n_threads;
    nt = 1;
#endif
    const int n_chunks = (fsize - body_start >= 1024 * 1024) ? std::clamp(nt, 1, 64) : 1;
    std::vector<size_t> c_off(static_cast<size_t>(n_chunks + 1), body_start);
    c_off[static_cast<size_t>(n_chunks)] = fsize;
    for (int k = 1; k < n_chunks; ++k) {
        size_t pos = body_start + ((fsize - body_start) * static_cast<size_t>(k)) / static_cast<size_t>(n_chunks);
        while (pos < fsize && data[pos] != '\n') ++pos;
        if (pos < fsize) ++pos;
        c_off[static_cast<size_t>(k)] = pos;
    }

    // Keep only the three labels needed after parsing. Deque entries do not
    // move as later runs arrive, including labels in short-string storage.
    std::vector<std::deque<std::string>> labels(static_cast<size_t>(n_chunks));
    const long page_bytes = ::sysconf(_SC_PAGESIZE);
    const size_t page = page_bytes > 0 ? static_cast<size_t>(page_bytes) : 0;
    // A square tile balances the number of page release calls with the
    // number of completed pages still resident. No parsing depends on it.
    const size_t tile = page ? page * static_cast<size_t>(std::sqrt(fsize / page + 1)) : 0;
    std::vector<std::vector<ParsedRun>> ch_runs(static_cast<size_t>(n_chunks));
    std::vector<std::vector<ParsedFrag>> ch_frags(static_cast<size_t>(n_chunks));
    std::vector<uint8_t> ch_fail(static_cast<size_t>(n_chunks), 0);

    bool need_fallback = false;
    {
        py::gil_scoped_release rel;
#ifdef _OPENMP
        #pragma omp parallel for num_threads(n_chunks) schedule(static) if(n_chunks > 1)
#endif
        for (int ck = 0; ck < n_chunks; ++ck) {
            size_t p = c_off[static_cast<size_t>(ck)];
            size_t pend = c_off[static_cast<size_t>(ck + 1)];
            if (p >= pend) continue;
            auto& text = labels[static_cast<size_t>(ck)];
            // Round inwards: never advise away an adjacent reader's line.
            size_t drop = page ? ((p + page - 1) / page) * page : pend;
            auto& runs = ch_runs[static_cast<size_t>(ck)];
            auto& frags = ch_frags[static_cast<size_t>(ck)];
            size_t est_rows = (pend - p) / 160 + 16;
            frags.reserve(est_rows);
            runs.reserve(est_rows / 8 + 16);
            std::vector<std::string_view> fields(static_cast<size_t>(max_col + 1));

            while (p < pend) {
                if (page && p >= drop && p - drop >= tile) {
                    const size_t end = p - p % page;
                    ::madvise(static_cast<char*>(mp) + drop, end - drop, MADV_DONTNEED);
                    drop = end;
                }
                const char* ls = data + p;
                const char* nl = static_cast<const char*>(std::memchr(ls, '\n', pend - p));
                size_t llen = nl ? static_cast<size_t>(nl - ls) : (pend - p);
                p += nl ? (llen + 1) : llen;
                if (llen > 0 && ls[llen - 1] == '\r') --llen;
                if (llen == 0) continue;
                // Fall back to Python parser on non-ASCII bytes so invalid UTF-8 raises UnicodeDecodeError cleanly
                {
                    bool non_ascii = false;
                    for (size_t bi = 0; bi < llen; ++bi) {
                        if (static_cast<unsigned char>(ls[bi]) >= 0x80U) { non_ascii = true; break; }
                    }
                    if (non_ascii) { ch_fail[static_cast<size_t>(ck)] = 1; break; }
                }

                // Split up to max_col
                int fc = 0;
                const char* cur = ls;
                const char* lend = ls + llen;
                while (cur <= lend && fc <= max_col) {
                    const char* tb = static_cast<const char*>(std::memchr(cur, '\t', static_cast<size_t>(lend - cur)));
                    size_t fl = tb ? static_cast<size_t>(tb - cur) : static_cast<size_t>(lend - cur);
                    if (fl > 0 && cur[0] == '"') { ch_fail[static_cast<size_t>(ck)] = 1; break; }
                    fields[static_cast<size_t>(fc++)] = std::string_view(cur, fl);
                    if (!tb) break;
                    cur = tb + 1;
                }
                if (ch_fail[static_cast<size_t>(ck)]) break;
                if (fc <= max_col) { ch_fail[static_cast<size_t>(ck)] = 1; break; }

                if (c_decoy >= 0) {
                    int32_t dv = 0;
                    if (!parse_int_sv(fields[static_cast<size_t>(c_decoy)], dv)) {
                        ch_fail[static_cast<size_t>(ck)] = 1; break;
                    }
                    if (dv != 0) continue;
                }
                std::string_view mseq = fields[static_cast<size_t>(c_mseq)];
                int32_t z = 0;
                double fmz = 0.0, fint_s = 0.0;
                if (!parse_int_sv(fields[static_cast<size_t>(c_z)], z) ||
                    !parse_double_sv(fields[static_cast<size_t>(c_fmz)], fmz) ||
                    !parse_double_sv(fields[static_cast<size_t>(c_fint)], fint_s)) {
                    ch_fail[static_cast<size_t>(ck)] = 1; break;
                }
                uint8_t ftype = 2;
                if (c_ftype >= 0) {
                    auto ft = fields[static_cast<size_t>(c_ftype)];
                    if (!ft.empty()) {
                        char c0 = ft[0];
                        if (c0 == 'b' || c0 == 'B') ftype = 0;
                        else if (c0 == 'y' || c0 == 'Y') ftype = 1;
                    }
                }
                int16_t fnum = 0;
                if (c_fnum >= 0) {
                    int32_t fnv = 0;
                    if (!parse_int_sv(fields[static_cast<size_t>(c_fnum)], fnv) ||
                        fnv < static_cast<int32_t>(std::numeric_limits<int16_t>::min()) ||
                        fnv > static_cast<int32_t>(std::numeric_limits<int16_t>::max())) {
                        ch_fail[static_cast<size_t>(ck)] = 1; break;
                    }
                    fnum = static_cast<int16_t>(fnv);
                }
                if (ftype != 2 && fnum == 1) continue;          // a single residue: every peptide that ends alike shows it, but no decoy
                uint8_t fz = 1;
                if (c_fz >= 0) {
                    int32_t fzv = 1;
                    if (!parse_int_sv(fields[static_cast<size_t>(c_fz)], fzv) ||
                        fzv > static_cast<int32_t>(std::numeric_limits<uint8_t>::max())) {
                        ch_fail[static_cast<size_t>(ck)] = 1; break;
                    }
                    fz = static_cast<uint8_t>(std::max<int32_t>(1, fzv));
                }

                if (!runs.empty() && runs.back().z == z && runs.back().mseq == mseq) {
                    auto& prev = frags.back();
                    if (!(prev.fint_sort > fint_s || (prev.fint_sort == fint_s && prev.fmz <= fmz))) {
                        runs.back().sorted = false;
                    }
                    frags.push_back(ParsedFrag{fmz, fint_s, ftype, fnum, fz});
                    runs.back().frag_count += 1;
                } else {
                    double pmz = 0.0, irt = 0.0;
                    if (!parse_double_sv(fields[static_cast<size_t>(c_pmz)], pmz)) {
                        ch_fail[static_cast<size_t>(ck)] = 1; break;
                    }
                    if (c_irt >= 0 && !parse_double_sv(fields[static_cast<size_t>(c_irt)], irt)) {
                        ch_fail[static_cast<size_t>(ck)] = 1; break;
                    }
                    double mob = std::numeric_limits<double>::quiet_NaN();
                    if (c_mob >= 0) {
                        std::string_view msv = fields[static_cast<size_t>(c_mob)];
                        while (!msv.empty() && (msv.front() == ' ' || msv.front() == '	')) msv.remove_prefix(1);
                        while (!msv.empty() && (msv.back() == ' ' || msv.back() == '	')) msv.remove_suffix(1);
                        if (!msv.empty() && msv != "nan" && msv != "NaN" && msv != "NAN" && msv != "NA") {
                            double mv = 0.0;
                            if (!parse_double_sv(msv, mv)) {
                                ch_fail[static_cast<size_t>(ck)] = 1; break;
                            }
                            if (mv > 0.0) mob = mv;
                        }
                    }
                    ParsedRun rr;
                    rr.mseq = mseq;
                    rr.z = z;
                    rr.pmz = pmz;
                    rr.irt = irt;
                    rr.mob = mob;
                    if (c_strip >= 0) { rr.strip = fields[static_cast<size_t>(c_strip)]; rr.has_strip = true; }
                    if (c_prot >= 0) { rr.prot = fields[static_cast<size_t>(c_prot)]; rr.has_prot = true; }
                    std::string& kept = text.emplace_back();
                    kept.reserve(rr.mseq.size() + rr.strip.size() + rr.prot.size());
                    kept.append(rr.mseq);
                    if (rr.has_strip) kept.append(rr.strip);
                    if (rr.has_prot) kept.append(rr.prot);
                    const std::string_view view(kept);
                    rr.mseq = view.substr(0, rr.mseq.size());
                    if (rr.has_strip) rr.strip = view.substr(rr.mseq.size(), rr.strip.size());
                    if (rr.has_prot) rr.prot = view.substr(rr.mseq.size() + rr.strip.size());
                    rr.frag_start = frags.size();
                    rr.frag_count = 1;
                    rr.chunk_id = static_cast<uint16_t>(ck);
                    rr.sorted = true;
                    frags.push_back(ParsedFrag{fmz, fint_s, ftype, fnum, fz});
                    runs.push_back(rr);
                }
            }
        }
        for (int ck = 0; ck < n_chunks; ++ck) {
            if (ch_fail[static_cast<size_t>(ck)]) { need_fallback = true; break; }
        }
    }
    if (need_fallback) return py::none();
    mg.unmap();

    // Merge all runs across chunks (deduplicating split boundary runs & any interleaved runs)
    BuiltDecoyLib built;
    std::vector<std::string> tgt_mseq, tgt_prot;
    std::vector<double> tgt_mob;
    bool empty_after_decoy = false;
    {
        py::gil_scoped_release rel;
        size_t tot_runs = 0;
        for (int ck = 0; ck < n_chunks; ++ck) tot_runs += ch_runs[static_cast<size_t>(ck)].size();
        if (tot_runs == 0) {
            empty_after_decoy = true;
        } else {
            struct Group {
                ParsedRun head;
                std::vector<std::pair<uint16_t, std::pair<size_t, size_t>>> extra;
                bool all_sorted = true;
            };
            std::vector<Group> groups;
            groups.reserve(tot_runs);
            std::unordered_map<SvChargeKey, size_t, SvChargeHash> gmap;
            gmap.reserve(tot_runs * 2 + 16);

            for (int ck = 0; ck < n_chunks; ++ck) {
                for (const auto& rr : ch_runs[static_cast<size_t>(ck)]) {
                    SvChargeKey key{rr.mseq, rr.z};
                    auto [it, ins] = gmap.emplace(key, groups.size());
                    if (ins) {
                        groups.push_back(Group{rr, {}, rr.sorted});
                    } else {
                        auto& g = groups[it->second];
                        g.extra.emplace_back(rr.chunk_id, std::make_pair(rr.frag_start, rr.frag_count));
                        g.all_sorted = false;
                    }
                }
            }
            ch_runs.clear();
            gmap.clear();
            gmap.rehash(0);
            const size_t ng = groups.size();
            // Sort canonically by f"{mseq}_{z}" (exact match to library.py!)
            auto cmp_key = [&](size_t a, size_t b) {
                const auto& ga = groups[a].head;
                const auto& gb = groups[b].head;
                if (ga.mseq == gb.mseq) {
                    char ba[24], bb[24];
                    auto ra = std::to_chars(ba, ba + 24, ga.z);
                    auto rb = std::to_chars(bb, bb + 24, gb.z);
                    return std::string_view(ba, static_cast<size_t>(ra.ptr - ba)) < std::string_view(bb, static_cast<size_t>(rb.ptr - bb));
                }
                // Compare ga.mseq + "_" + str(ga.z) vs gb.mseq + "_" + str(gb.z)
                const size_t na = ga.mseq.size(), nb = gb.mseq.size();
                const size_t nm = std::min(na, nb);
                int c = std::memcmp(ga.mseq.data(), gb.mseq.data(), nm);
                if (c != 0) return c < 0;
                char sa[32], sb[32];
                sa[0] = '_'; sb[0] = '_';
                auto ra = std::to_chars(sa + 1, sa + 32, ga.z);
                auto rb = std::to_chars(sb + 1, sb + 32, gb.z);
                std::string_view ta(sa, static_cast<size_t>(ra.ptr - sa));
                std::string_view tb(sb, static_cast<size_t>(rb.ptr - sb));
                auto get_ch = [](std::string_view m, std::string_view t, size_t idx) noexcept -> unsigned char {
                    return static_cast<unsigned char>(idx < m.size() ? m[idx] : t[idx - m.size()]);
                };
                const size_t la = na + ta.size(), lb = nb + tb.size();
                for (size_t i = nm; i < std::min(la, lb); ++i) {
                    unsigned char ca = get_ch(ga.mseq, ta, i);
                    unsigned char cb = get_ch(gb.mseq, tb, i);
                    if (ca != cb) return ca < cb;
                }
                return la < lb;
            };
            std::vector<size_t> g_ord(ng);
            for (size_t i = 0; i < ng; ++i) g_ord[i] = i;
            std::sort(g_ord.begin(), g_ord.end(), cmp_key);

            std::vector<std::string> tgt_seq(ng);
            tgt_mseq.resize(ng);
            tgt_prot.resize(ng);
            std::vector<double> tgt_pmz(ng), tgt_irt(ng);
            if (c_mob >= 0) tgt_mob.assign(ng, std::numeric_limits<double>::quiet_NaN());
            std::vector<int32_t> tgt_z(ng);
            std::vector<int64_t> tgt_foff(ng + 1, 0);
            for (size_t i = 0; i < ng; ++i) {
                const auto& g = groups[g_ord[i]];
                size_t cnt = g.head.frag_count;
                for (const auto& ex : g.extra) cnt += ex.second.second;
                tgt_foff[i + 1] = tgt_foff[i] + static_cast<int64_t>(std::min<size_t>(cnt, static_cast<size_t>(max_frags_per_prec)));
            }
            const size_t tot_f = static_cast<size_t>(tgt_foff[ng]);
            std::vector<double> tgt_fmz(tot_f);
            std::vector<float> tgt_fint(tot_f);
            std::vector<uint8_t> tgt_ftype(tot_f);
            std::vector<int16_t> tgt_fnum(tot_f);
            std::vector<uint8_t> tgt_fz(tot_f);

#ifdef _OPENMP
            #pragma omp parallel num_threads(nt) if(nt > 1 && ng >= 4096)
#endif
            {
                std::vector<ParsedFrag> scratch;
                scratch.reserve(32);
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int64_t ii = 0; ii < static_cast<int64_t>(ng); ++ii) {
                    size_t i = static_cast<size_t>(ii);
                    const auto& g = groups[g_ord[i]];
                    const auto& h = g.head;
                    tgt_mseq[i].assign(h.mseq.data(), h.mseq.size());
                    if (h.has_strip) tgt_seq[i].assign(h.strip.data(), h.strip.size());
                    else tgt_seq[i] = strip_mod_seq_sv(h.mseq);
                    if (h.has_prot) tgt_prot[i].assign(h.prot.data(), h.prot.size());
                    else tgt_prot[i] = "UNKNOWN";
                    tgt_pmz[i] = h.pmz;
                    tgt_z[i] = h.z;
                    tgt_irt[i] = h.irt;
                    if (c_mob >= 0) tgt_mob[i] = h.mob;

                    size_t dst = static_cast<size_t>(tgt_foff[i]);
                    size_t keep = static_cast<size_t>(tgt_foff[i + 1] - tgt_foff[i]);
                    const ParsedFrag* src_p = nullptr;
                    if (g.extra.empty() && g.all_sorted) {
                        src_p = ch_frags[h.chunk_id].data() + h.frag_start;
                    } else {
                        scratch.clear();
                        const auto& vf0 = ch_frags[h.chunk_id];
                        scratch.insert(scratch.end(), vf0.begin() + h.frag_start, vf0.begin() + h.frag_start + h.frag_count);
                        for (const auto& ex : g.extra) {
                            const auto& vfe = ch_frags[ex.first];
                            scratch.insert(scratch.end(), vfe.begin() + ex.second.first, vfe.begin() + ex.second.first + ex.second.second);
                        }
                        std::stable_sort(scratch.begin(), scratch.end(), [](const ParsedFrag& a, const ParsedFrag& b) {
                            if (a.fint_sort != b.fint_sort) return a.fint_sort > b.fint_sort;
                            return a.fmz < b.fmz;
                        });
                        src_p = scratch.data();
                    }
                    for (size_t k = 0; k < keep; ++k) {
                        tgt_fmz[dst + k] = src_p[k].fmz;
                        tgt_fint[dst + k] = std::max(0.0f, static_cast<float>(src_p[k].fint_sort));
                        tgt_ftype[dst + k] = src_p[k].ftype;
                        tgt_fnum[dst + k] = src_p[k].fnum;
                        tgt_fz[dst + k] = src_p[k].fz;
                    }
                }
            }
            // All target spans and labels now own their data. Drop the
            // fragment and grouping intermediates before expanding families.
            ch_frags.clear();
            std::vector<Group>().swap(groups);
            labels.clear();
            built = expand_library_with_decoys(
                tgt_seq, tgt_pmz.data(), tgt_z.data(), tgt_irt.data(),
                tgt_foff.data(), tgt_fmz.data(), tgt_fint.data(),
                tgt_ftype.data(), tgt_fnum.data(), tgt_fz.data(),
                n_decoys_per_target, nt, decoy_seed
            );
        }
    }
    if (empty_after_decoy) {
        py::dict d;
        d["empty"] = true;
        return d;
    }

    // Consume each native vector before constructing the Python labels.
    // NumPy still owns each contiguous, writable array, including empty ones.
    auto take = []<typename T>(std::vector<T>& source) {
        std::vector<T> values = std::move(source);
        return vec_to_np(values);
    };
    py::dict d;
    d["empty"] = false;
    d["prec_mz"] = take(built.prec_mz);
    d["charge"] = take(built.charge);
    d["irt"] = take(built.irt);
    d["pair_id"] = take(built.pair_id);
    d["decoy_rank"] = take(built.decoy_rank);
    d["frag_offsets"] = take(built.frag_offsets);
    d["frag_mz"] = take(built.frag_mz);
    d["frag_int"] = take(built.frag_int);
    if (c_mob >= 0) {
        const size_t n_out = built.pep_seq.size();
        const size_t width_m = static_cast<size_t>(n_decoys_per_target) + 1;
        std::vector<double> out_mob(n_out, std::numeric_limits<double>::quiet_NaN());
        for (size_t base = 0; base < n_out; base += width_m) {
            const double mv = tgt_mob[static_cast<size_t>(built.orig_tgt_idx[base])];
            for (size_t r = 0; r < width_m; ++r) out_mob[base + r] = mv;
        }
        d["mobility"] = take(out_mob);
    }

    const size_t rows = built.pep_seq.size();
    py::list peptides(rows), modified(rows), proteins(rows);
    if (!peptides || !modified || !proteins) throw py::error_already_set();
    auto put = [](py::list& dest, size_t i, const std::string& s) {
        PyObject* value = PyUnicode_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size()));
        if (!value) throw py::error_already_set();
        PyList_SET_ITEM(dest.ptr(), static_cast<Py_ssize_t>(i), value);
    };
    auto share = [](py::list& dest, size_t i, const py::list& from, size_t j) {
        PyObject* item = PyList_GET_ITEM(from.ptr(), static_cast<Py_ssize_t>(j));
        Py_INCREF(item);
        PyList_SET_ITEM(dest.ptr(), static_cast<Py_ssize_t>(i), item);
    };
    // A protein name and all its prefixed names are identical across its
    // peptide families. Share the immutable strings, never the mutable lists.
    std::unordered_map<std::string_view, size_t> first_family;
    const size_t width = static_cast<size_t>(n_decoys_per_target) + 1;
    for (size_t base = 0; base < rows; base += width) {
        const size_t oi = static_cast<size_t>(built.orig_tgt_idx[base]);
        const auto& ms = tgt_mseq[oi];
        const auto& prot = tgt_prot[oi];
        const auto [first, fresh] = first_family.try_emplace(prot, base);
        for (size_t rank = 0; rank < width; ++rank) {
            const size_t row = base + rank;
            const std::string& seq = built.pep_seq[row];
            put(peptides, row, seq);
            if (rank) put(modified, row, project_mod_seq_to_decoy(ms, seq, static_cast<int32_t>(rank)));
            else if (ms == seq) share(modified, row, peptides, row);
            else put(modified, row, ms);
            if (!fresh) share(proteins, row, proteins, first->second + rank);
            else if (rank) put(proteins, row, "DECOY_" + std::to_string(rank) + "|" + prot);
            else put(proteins, row, prot);
        }
    }
    d["pep_seq"] = std::move(peptides);
    d["mod_seq"] = std::move(modified);
    d["proteins"] = std::move(proteins);
    return d;
#endif
}

} // namespace

inline int omp_max_threads() noexcept {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Peptide-spectrum matches handed over by the pipeline (owning copy of the columns).
struct MatchTable {
    std::vector<int32_t> spec, charge;
    std::string residues;
    std::vector<int64_t> offset;
    std::vector<int16_t> mod_pos;
    std::vector<double> mod_mass, mod_move;
    int n_mod = 0;

    MatchTable(const std::vector<int32_t>& spec_idx, const std::vector<std::string>& sequences, const std::vector<int32_t>& z,
               py::array_t<int16_t, py::array::c_style | py::array::forcecast> positions,
               py::array_t<double, py::array::c_style | py::array::forcecast> masses,
               std::optional<py::array_t<double, py::array::c_style | py::array::forcecast>> moves)
        : spec(spec_idx), charge(z) {
        const size_t n = spec.size();
        if (sequences.size() != n || charge.size() != n || positions.ndim() != 2 || masses.ndim() != 2
            || static_cast<size_t>(positions.shape(0)) != n || static_cast<size_t>(masses.shape(0)) != n || positions.shape(1) != masses.shape(1)) {
            throw std::invalid_argument("MatchTable: column lengths differ");
        }
        n_mod = static_cast<int>(positions.shape(1));
        offset.reserve(n + 1);
        offset.push_back(0);
        for (const auto& s : sequences) { residues += s; offset.push_back(static_cast<int64_t>(residues.size())); }
        mod_pos.assign(positions.data(), positions.data() + positions.size());
        mod_mass.assign(masses.data(), masses.data() + masses.size());
        if (moves) {
            if (moves->ndim() != 2 || moves->shape(0) != masses.shape(0) || moves->shape(1) != masses.shape(1)) throw std::invalid_argument("MatchTable: column lengths differ");
            mod_move.assign(moves->data(), moves->data() + moves->size());
        }
    }
    MatchBatch view(const SpectraRun& run) const {
        for (int32_t s : spec) if (s < 0 || s >= run.n_spectra) throw std::out_of_range("MatchTable: spectrum index outside the run");
        return columns();
    }
    MatchBatch columns() const {        // without the spectra
        return MatchBatch{static_cast<int64_t>(spec.size()), spec.data(), residues.data(), offset.data(), charge.data(), mod_pos.data(), mod_mass.data(), n_mod, mod_move.empty() ? nullptr : mod_move.data()};
    }
};

// The spectrum models of one run, one per cross-fitting fold.
struct SpectrumModels {
    std::vector<spectrum_model::Model> folds;
    ResidueMasses masses;
    FragmentTolerance tol;
    double mz_lo = 0.0, mz_hi = 0.0;

    void check_matches(const SpectraRun& run, const MatchBatch& b, const ArrC<int32_t>& fold, const Unmixed* unmixed) const {
        if (fold.size() != b.n) throw std::invalid_argument("matches: one fold per match");
        if (unmixed != nullptr && unmixed->claimed.size() != run.mz.size()) throw std::invalid_argument("matches: unmixed claims do not match run peak count");
        for (py::ssize_t i = 0; i < fold.size(); ++i) if (fold.at(i) < 0 || fold.at(i) >= static_cast<int32_t>(folds.size())) throw std::out_of_range("matches: unknown fold");
    }
    void check_sites(const SpectraRun& run, const MatchBatch& b, const ArrC<int32_t>& k, const ArrC<int32_t>& fold, const Unmixed* unmixed, int64_t limit) const {
        if (k.size() != b.n || fold.size() != b.n) throw std::invalid_argument("sites: column lengths differ");
        if (limit < 1) throw std::invalid_argument("sites: limit must be positive");
        if (unmixed != nullptr && unmixed->claimed.size() != run.mz.size()) throw std::invalid_argument("sites: unmixed claims do not match run peak count");
        for (py::ssize_t i = 0; i < k.size(); ++i) {
            if (k.at(i) < 0 || k.at(i) > spectrum_model::kMaxLength) throw std::out_of_range("sites: number of phosphates");
            if (fold.at(i) < 0 || fold.at(i) >= static_cast<int32_t>(folds.size())) throw std::out_of_range("sites: unknown fold");
        }
    }
};

static SearchSettings search_settings(
    double pre_tol_ppm, double pre_shift_ppm, double frag_tol_ppm, double frag_tol_da, double frag_shift_ppm, double frag_shift_da, int min_iso_err, int max_iso_err,
    int min_charge, int max_charge, bool include_phospho_nl, double pre_sigma_ppm, double frag_sigma_ppm, double frag_sigma_da, std::array<double, 4> iso_log_prior
) {
    SearchSettings set;
    set.fragment = {frag_tol_ppm, frag_tol_da, frag_shift_ppm, frag_shift_da};
    set.fragment_sigma_ppm = frag_sigma_ppm; set.fragment_sigma_da = frag_sigma_da;
    set.precursor_tol_ppm = pre_tol_ppm; set.precursor_shift_ppm = pre_shift_ppm; set.precursor_sigma_ppm = pre_sigma_ppm;
    set.min_isotope = min_iso_err; set.max_isotope = max_iso_err;
    set.min_charge = min_charge; set.max_charge = max_charge;
    set.isotope_log_prior = iso_log_prior;
    set.phospho_losses = include_phospho_nl;
    return set;
}

struct BoostedRegression {
    ForestEvaluator forest;
    BoostReport report;
    int columns = 0;
};

PYBIND11_MODULE(_cupella_ext, m) {
    m.doc() = "CUPELLA C++20 core extension (OpenMP-optional, deterministic)";

    // The C library keeps what has been freed, also between runs of which each needs gigabytes; this returns it to the system.
    m.def("give_back_memory", []() {
#ifdef __GLIBC__
        malloc_trim(0);
#endif
    }, py::call_guard<py::gil_scoped_release>());
    m.def("has_openmp", []() {
#ifdef _OPENMP
        return true;
#else
        return false;
#endif
    });

    py::class_<SpectraRun>(m, "SpectraRun")
        .def_readonly("n_spectra", &SpectraRun::n_spectra)
        .def("n_peaks", [](const SpectraRun& r) { return static_cast<int64_t>(r.mz.size()); })
        .def("to_dict", &run_to_dict)
        .def("metadata", [](const SpectraRun& r) {
            py::dict d;
            d["n_spectra"] = r.n_spectra;
            d["n_peaks"] = static_cast<int64_t>(r.mz.size());
            d["offsets"] = vec_to_np(r.offsets);
            d["scan_num"] = vec_to_np(r.scan_num);
            d["ms_level"] = vec_to_np(r.ms_level);
            d["rt_min"] = vec_to_np(r.rt_min);
            d["precursor_mz"] = vec_to_np(r.precursor_mz);
            d["iso_target"] = vec_to_np(r.iso_target);
            d["iso_lower"] = vec_to_np(r.iso_lower);
            d["iso_upper"] = vec_to_np(r.iso_upper);
            d["precursor_charge"] = vec_to_np(r.precursor_charge);
            d["parent_spec_idx"] = vec_to_np(r.parent_spec_idx);
            d["faims_cv"] = vec_to_np(r.faims_cv);
            d["mobility_lo"] = vec_to_np(r.mobility_lo);
            d["mobility_hi"] = vec_to_np(r.mobility_hi);
            return d;
        })
        .def("spectrum_peaks", [](const SpectraRun& r, int64_t idx) {
            if (idx < 0 || idx >= r.n_spectra) throw std::out_of_range("spectrum index out of range");
            int64_t lo = r.offsets[static_cast<size_t>(idx)];
            int64_t hi = r.offsets[static_cast<size_t>(idx + 1)];
            size_t n = static_cast<size_t>(hi - lo);
            py::array_t<double> amz(n);
            py::array_t<float> ai(n);
            if (n > 0) {
                std::memcpy(amz.mutable_data(), r.mz.data() + lo, n * sizeof(double));
                std::memcpy(ai.mutable_data(), r.intensity.data() + lo, n * sizeof(float));
            }
            return py::make_tuple(amz, ai);
        })
        .def_property_readonly("has_mobility", [](const SpectraRun& r) { return !r.mobility.empty(); })
        .def_readonly("mobility_peak", &SpectraRun::mobility_peak)
        .def("spectrum_mobility", [](const SpectraRun& r, int64_t idx) {
            if (idx < 0 || idx >= r.n_spectra) throw std::out_of_range("spectrum index out of range");
            if (r.mobility.empty()) return std::vector<float>();
            return std::vector<float>(r.mobility.begin() + r.offsets[static_cast<size_t>(idx)], r.mobility.begin() + r.offsets[static_cast<size_t>(idx) + 1]);
        });

    m.def("read_tims", [](const std::string& path, const std::vector<int64_t>& offset, const std::vector<int32_t>& scans, const std::vector<double>& temperature1, const std::vector<double>& temperature2,
                          const std::vector<double>& scale, const std::vector<double>& mobility, const std::vector<int32_t>& piece_frame, const std::vector<int32_t>& piece_spectrum,
                          const std::vector<int32_t>& piece_from, const std::vector<int32_t>& piece_to,
                          const std::vector<uint8_t>& level, const std::vector<float>& minute, const std::vector<double>& precursor,
                          const std::vector<double>& lower, const std::vector<double>& upper, const std::vector<int32_t>& charge, const std::array<double, 2>& spread, const std::array<int32_t, 2>& least_points, int64_t n_points, int n_threads) {
        if (scale.size() != 11) throw std::invalid_argument("read_tims: the mass scale has 11 numbers");
        const tims::MassScale s{scale[0], scale[1], scale[2], scale[3], scale[4], scale[5], scale[6], scale[7], scale[8], scale[9], scale[10]};
        return tims::read({path, offset, scans}, temperature1, temperature2, s, mobility, {piece_frame, piece_spectrum, piece_from, piece_to}, {level, minute, precursor, lower, upper, charge},
                          {spread[0], spread[1]}, least_points, std::max<int64_t>(0, n_points), n_threads);
    }, py::call_guard<py::gil_scoped_release>());
    m.def("unzstd", [](const std::string& data) {
        std::vector<uint8_t> out;
        zstd::Decoder unpack;
        unpack(reinterpret_cast<const uint8_t*>(data.data()), data.size(), out);
        return py::bytes(reinterpret_cast<const char*>(out.data()), out.size());
    });
    m.def("tims_separations", [](const std::string& path, const std::vector<int64_t>& offset, const std::vector<int32_t>& scans, const std::vector<int32_t>& frames, int bins, int apart) {
        if (bins < 0 || apart < 0) throw std::invalid_argument("tims_separations: bins and apart must be non-negative");
        if (offset.size() != scans.size()) throw std::invalid_argument("tims_separations: offset and scans length mismatch");
        std::vector<double> histogram(static_cast<size_t>(bins + 1) * static_cast<size_t>(apart + 1), 0.0);
        const tims::Frames f{path, offset, scans};
        tims::Frames::Reader reader(f);
        tims::Centroids join({8.0, 1.0});
        std::vector<tims::Point> points;
        for (const int32_t k : frames) { reader.points(k, points); join.separations(points, bins, apart, histogram); }
        return histogram;
    }, py::call_guard<py::gil_scoped_release>());
    m.def("tims_centroids", [](const std::string& path, const std::vector<int64_t>& offset, const std::vector<int32_t>& scans, const std::vector<int32_t>& frames, double spread_scans, double spread_bins, double climb) {
        if (offset.size() != scans.size()) throw std::invalid_argument("tims_centroids: offset and scans length mismatch");
        if (!(spread_scans > 0.0) || !(spread_bins > 0.0) || !(climb > 0.0)) throw std::invalid_argument("tims_centroids: spread and climb must be positive");
        const tims::Frames f{path, offset, scans};
        tims::Frames::Reader reader(f);
        tims::Centroids join({spread_scans, spread_bins}, climb);
        std::vector<tims::Point> points;
        std::vector<tims::Centroid> found;
        std::vector<int32_t> frame, count;
        std::vector<double> bin, scan;
        std::vector<float> signal;
        for (const int32_t k : frames) { reader.points(k, points); join(points, found); for (const auto& c : found) { frame.push_back(k); bin.push_back(c.bin); scan.push_back(c.scan); signal.push_back(c.signal); count.push_back(c.points); } }
        return std::make_tuple(vec_to_np(frame), vec_to_np(bin), vec_to_np(scan), vec_to_np(signal), vec_to_np(count));
    });

    m.def("mobility_slices", &tims::slices, py::arg("run"), py::arg("width"), py::arg("cut_fragments"), py::arg("n_threads") = 0, py::call_guard<py::gil_scoped_release>());
    m.def("survey_mobility", [](const SpectraRun& run, ArrC<int32_t> spec_idx, ArrC<double> mz, double tol_ppm) {
        if (mz.size() != spec_idx.size() || run.mobility.size() != run.mz.size()) throw std::invalid_argument("survey_mobility: one m/z per spectrum of a run with mobilities");
        for (py::ssize_t i = 0; i < spec_idx.size(); ++i) if (spec_idx.data()[i] < 0 || spec_idx.data()[i] >= run.n_spectra) throw std::out_of_range("survey_mobility: no such spectrum");
        return vec_to_np(tims::survey_mobility(run, unmix_detail::adjacent_survey(run), spec_idx.data(), mz.data(), static_cast<size_t>(spec_idx.size()), tol_ppm));
    });

    m.def("read_mzml", &read_mzml, py::arg("path"), py::arg("n_threads") = 0,
          py::call_guard<py::gil_scoped_release>());
    m.def("read_mgf", &read_mgf, py::arg("path"),
          py::call_guard<py::gil_scoped_release>());
    m.def("from_arrays", &build_run_from_arrays,
          py::arg("offsets"), py::arg("mz"), py::arg("intensity"), py::arg("scan_num"),
          py::arg("ms_level"), py::arg("rt_min"), py::arg("precursor_mz"),
          py::arg("iso_lower"), py::arg("iso_upper"), py::arg("precursor_charge"),
          py::arg("parent_spec_idx") = py::none(), py::arg("faims_cv") = py::none());

    py::class_<DigestDB>(m, "DigestDB")
        .def_readonly("n_pairs", &DigestDB::n_pairs)
        .def_readonly("n_decoys_per_target", &DigestDB::n_decoys_per_target)
        .def_readonly("protein_names", &DigestDB::protein_names)
        .def_readonly("target_peps_il", &DigestDB::target_peps_il)
        .def("residue_masses", [](const DigestDB& db) { return ResidueMasses{db.aa_table, db.static_nterm_mass, db.static_cterm_mass}; })
        .def("variable_mod_masses", [](const DigestDB& db) { return vec_to_np(std::vector<double>(db.var_mod_mass.begin(), db.var_mod_mass.end())); })
        .def("n_sequences", [](const DigestDB& db) { return static_cast<int64_t>(db.n_sequences()); })
        .def("n_peptidoforms", [](const DigestDB& db) { return static_cast<int64_t>(db.forms.size()); })
        .def("get_sequences", [](const DigestDB& db, const std::vector<int32_t>& ids) {
            const size_t ns = db.n_sequences();
            std::vector<std::string> out;
            out.reserve(ids.size());
            for (int32_t id : ids) {
                if (id < 0 || static_cast<size_t>(id) >= ns) throw std::out_of_range("seq_idx out of range");
                out.emplace_back(db.seq_view(id));
            }
            return out;
        })
        .def("get_target_peps_il", [](const DigestDB& db, const std::vector<int32_t>& ids) {
            std::vector<std::string> out;
            out.reserve(ids.size());
            for (int32_t id : ids) out.push_back(db.target_peps_il.at(static_cast<size_t>(id)));
            return out;
        })
        .def("all_sequences", [](const DigestDB& db) {
            const size_t ns = db.n_sequences();
            std::vector<std::string> out;
            out.reserve(ns);
            for (size_t i = 0; i < ns; ++i) out.emplace_back(db.seq_view(static_cast<int32_t>(i)));
            return out;
        })
        .def("pep_prot_csr", [](const DigestDB& db) {
            return py::make_tuple(vec_to_np(db.pep_prot_offsets), vec_to_np(db.pep_prot_ids));
        })
        .def("sorted_masses", [](const DigestDB& db) { return vec_to_np(db.sorted_masses); })
        .def("peptidoform_missed", [](const DigestDB& db) {
            py::array_t<uint8_t> out(static_cast<py::ssize_t>(db.forms.size()));
            for (size_t i = 0; i < db.forms.size(); ++i) out.mutable_data()[i] = db.peptidoform(i).missed;
            return out;
        })
        .def("peptidoform_semi", [](const DigestDB& db) {
            py::array_t<uint8_t> out(static_cast<py::ssize_t>(db.forms.size()));
            for (size_t i = 0; i < db.forms.size(); ++i) out.mutable_data()[i] = db.peptidoform(i).semi;
            return out;
        })
        .def("peptidoform_modifications", [](const DigestDB& db) {
            const size_t n = db.forms.size();
            py::array_t<int8_t> pos(std::vector<py::ssize_t>{static_cast<py::ssize_t>(n), 2});
            py::array_t<uint8_t> type(std::vector<py::ssize_t>{static_cast<py::ssize_t>(n), 2});
            for (size_t i = 0; i < n; ++i) for (size_t m = 0; m < 2; ++m) {
                const bool used = m < db.forms[i].count();
                pos.mutable_at(i, m) = used ? db.forms[i].mod_pos[m] : static_cast<int8_t>(-1);
                type.mutable_at(i, m) = used ? db.forms[i].mod_type[m] : static_cast<uint8_t>(0);
            }
            return py::make_tuple(pos, type);
        })
        .def("analytical_library", [](const DigestDB& db, double lo, double hi, const std::vector<int32_t>& charges,
                                      std::optional<int64_t> max_precursors) {
            analytical::Plan plan;
            try {
                py::gil_scoped_release release;
                plan = analytical::plan(db, lo, hi, charges, max_precursors);
            } catch (const std::domain_error& exc) {
                PyErr_SetString(PyExc_ZeroDivisionError, exc.what());
                throw py::error_already_set();
            }
            const int32_t ranks = db.n_decoys_per_target + 1;
            const py::ssize_t n = static_cast<py::ssize_t>(plan.groups.size()) * ranks;
            py::array_t<double> mz(n), irt(n), frag_mz(plan.n_frag);
            py::array_t<int32_t> charge(n), pair(n), rank(n);
            py::array_t<int64_t> offsets(n + 1);
            py::array_t<float> frag_int(plan.n_frag);
            {
                py::gil_scoped_release release;
                analytical::fill(db, plan, mz.mutable_data(), charge.mutable_data(), irt.mutable_data(),
                                 pair.mutable_data(), rank.mutable_data(), offsets.mutable_data(),
                                 frag_mz.mutable_data(), frag_int.mutable_data());
            }
            // Charges of one digest pair share immutable sequence and protein strings.
            py::list peptides, modified, proteins;
            std::vector<py::str> seq(ranks), mod(ranks), prot(ranks);
            int32_t last = -1;
            for (const auto& g : plan.groups) {
                if (g.family != last) {
                    last = g.family;
                    const int32_t op = db.families[static_cast<size_t>(last)].original;
                    std::string names;
                    for (int64_t k = db.pep_prot_offsets[op]; k < db.pep_prot_offsets[op + 1]; ++k) {
                        if (k > db.pep_prot_offsets[op]) names += ';';
                        names += db.protein_names[db.pep_prot_ids[k]];
                    }
                    for (int32_t j = 0; j < ranks; ++j) {
                        const auto s = db.seq_view(last * ranks + j);
                        seq[j] = py::str(s.data(), s.size());
                        if (j == 0) {
                            mod[j] = seq[j];
                            prot[j] = py::str(names);
                        } else {
                            const auto prefix = "DECOY_" + std::to_string(j);
                            mod[j] = py::str((prefix + '_').append(s));
                            prot[j] = py::str(prefix + '|' + names);
                        }
                    }
                }
                for (int32_t j = 0; j < ranks; ++j) {
                    peptides.append(seq[j]);
                    modified.append(mod[j]);
                    proteins.append(prot[j]);
                }
            }
            py::dict out;
            out["precursor_mz"] = mz; out["charge"] = charge; out["irt"] = irt;
            out["pair_id"] = pair; out["decoy_rank"] = rank;
            out["pep_seq"] = peptides; out["mod_seq"] = modified; out["proteins"] = proteins;
            out["frag_offsets"] = offsets; out["frag_mz"] = frag_mz; out["frag_int"] = frag_int;
            return out;
        })
        // The forms at the given places: sequence, pair, number of the decoy, peptide, mass, missed cleavages, whether an end is
        // unspecific, and sites and codes of up to two modifications.
        .def("peptidoforms_at", [](const DigestDB& db, const ArrC<int64_t>& places) {
            const py::ssize_t n = places.size();
            py::array_t<int32_t> sequence(n), pair(n), rank(n), peptide(n);
            py::array_t<double> mass(n);
            py::array_t<uint8_t> missed(n), semi(n);
            py::array_t<int8_t> pos(std::vector<py::ssize_t>{n, 2});
            py::array_t<uint8_t> kind(std::vector<py::ssize_t>{n, 2});
            for (py::ssize_t i = 0; i < n; ++i) {
                const int64_t at = places.data()[i];
                if (at < 0 || at >= static_cast<int64_t>(db.forms.size())) throw std::out_of_range("peptidoforms_at: no form at this place");
                const Peptidoform f = db.peptidoform(static_cast<size_t>(at));
                sequence.mutable_data()[i] = f.seq_idx; pair.mutable_data()[i] = f.pair_id; rank.mutable_data()[i] = f.decoy_rank; peptide.mutable_data()[i] = f.orig_pep_id;
                mass.mutable_data()[i] = f.neutral_mass; missed.mutable_data()[i] = f.missed; semi.mutable_data()[i] = f.semi;
                for (int m = 0; m < 2; ++m) {
                    pos.mutable_data()[2 * i + m] = m < f.n_mods ? f.mod_pos[m] : static_cast<int8_t>(-1);
                    kind.mutable_data()[2 * i + m] = m < f.n_mods ? f.mod_type[m] : static_cast<uint8_t>(0);
                }
            }
            return py::make_tuple(sequence, pair, rank, peptide, mass, missed, semi, pos, kind);
        })
        // Signature and missed cleavages of every form of a target.
        .def("target_forms", [](const DigestDB& db) {
            const auto of_target = [&](const FormKey& f) { return f.rank_slot % (db.n_decoys_per_target + 1) == 0; };
            const py::ssize_t n = std::count_if(db.forms.begin(), db.forms.end(), of_target);
            py::array_t<int64_t> signature(n);
            py::array_t<uint8_t> missed(n);
            py::ssize_t i = 0;
            for (size_t j = 0; j < db.forms.size(); ++j) {
                if (!of_target(db.forms[j])) continue;
                const Peptidoform f = db.peptidoform(j);
                signature.mutable_data()[i] = form_signature(f);
                missed.mutable_data()[i++] = f.missed;
            }
            return py::make_tuple(signature, missed);
        })
        // Places of all forms, of targets and of decoys, with one of the given signatures (in ascending order).
        .def("places_of", [](const DigestDB& db, const ArrC<int64_t>& signatures, [[maybe_unused]] int n_threads) {
            const int64_t *const wanted = signatures.data(), n_wanted = signatures.size(), n = static_cast<int64_t>(db.forms.size()), n_pairs = db.n_pairs;
            if (!std::is_sorted(wanted, wanted + n_wanted)) throw std::invalid_argument("places_of: signatures must be in ascending order");
            std::vector<int64_t> places;
            {
                py::gil_scoped_release release;
                std::vector<int64_t> first(static_cast<size_t>(n_pairs) + 1, 0);        // of the signatures of every pair
                for (int64_t k = 0; k < n_wanted; ++k) if (wanted[k] >= 0 && (wanted[k] >> 16) < n_pairs) ++first[static_cast<size_t>(wanted[k] >> 16) + 1];
                const int64_t skipped = std::lower_bound(wanted, wanted + n_wanted, int64_t{0}) - wanted;
                first[0] = skipped;
                for (size_t p = 1; p < first.size(); ++p) first[p] += first[p - 1];
                constexpr int64_t kPart = 1 << 18;
                std::vector<std::vector<int64_t>> found(static_cast<size_t>((n + kPart - 1) / kPart));
#ifdef _OPENMP
                #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(dynamic, 1)
#else
                (void)n_threads;
#endif
                for (int64_t part = 0; part < static_cast<int64_t>(found.size()); ++part) {
                    for (int64_t i = part * kPart; i < std::min(n, (part + 1) * kPart); ++i) {
                        const Peptidoform f = db.peptidoform(static_cast<size_t>(i));
                        const int64_t *const a = wanted + first[static_cast<size_t>(f.pair_id)], *const b = wanted + first[static_cast<size_t>(f.pair_id) + 1];
                        if (a != b && std::find(a, b, form_signature(f)) != b) found[static_cast<size_t>(part)].push_back(i);
                    }
                }
                for (const auto& f : found) places.insert(places.end(), f.begin(), f.end());
            }
            return vec_to_np(places);
        }, py::arg("signatures"), py::arg("n_threads") = 1)
        .def("peptidoform_summary", [](const DigestDB& db) {
            size_t n = db.forms.size();
            py::array_t<int32_t> sidx(n), pid(n), dr(n), op(n);
            py::array_t<double> nm(n);
            py::array_t<uint8_t> nmc(n);
            for (size_t i = 0; i < n; ++i) {
                const Peptidoform pf = db.peptidoform(i);
                sidx.mutable_at(i) = pf.seq_idx;
                pid.mutable_at(i) = pf.pair_id;
                dr.mutable_at(i) = pf.decoy_rank;
                op.mutable_at(i) = pf.orig_pep_id;
                nm.mutable_at(i) = pf.neutral_mass;
                nmc.mutable_at(i) = pf.missed;
            }
            return py::make_tuple(sidx, pid, dr, op, nm, nmc);
        });

    py::class_<cupella::detail::DigestPartitions>(m, "_DigestPartitions").def(py::init<>());

    m.def("build_digest_db", [](
              const std::vector<std::string>& prot_names,
              const std::vector<std::string>& prot_seqs,
              int min_len, int max_len, int max_missed, int n_decoys_per_target,
              bool var_ox_m, bool var_phospho_sty, bool var_pala,
              int max_var_mods, bool static_carbam_c, bool tryptic_digest, int n_threads,
              const std::vector<std::tuple<int, std::string, double>>& custom_var_mods,
              const std::vector<std::pair<std::string, double>>& custom_static_mods,
              int enzyme_code,
              int ext_shard_idx,
              int ext_n_shards,
              bool displaced_decoys,
              cupella::detail::DigestPartitions* partitions,
              uint64_t decoy_seed
          ) {
              (void)tryptic_digest;
              return build_digest_db(prot_names, prot_seqs, min_len, max_len, max_missed,
                                     n_decoys_per_target, var_ox_m, var_phospho_sty, var_pala,
                                     max_var_mods, static_carbam_c, n_threads,
                                     custom_var_mods, custom_static_mods, enzyme_code,
                                     ext_shard_idx, ext_n_shards, displaced_decoys, partitions, decoy_seed);
          },
          py::arg("prot_names"), py::arg("prot_seqs"),
          py::arg("min_len"), py::arg("max_len"), py::arg("max_missed"),
          py::arg("n_decoys_per_target"),
          py::arg("var_ox_m"), py::arg("var_phospho_sty"), py::arg("var_pala"),
          py::arg("max_var_mods"), py::arg("static_carbam_c"), py::arg("tryptic_digest") = true,
          py::arg("n_threads") = 0,
          py::arg("custom_var_mods") = std::vector<std::tuple<int, std::string, double>>{},
          py::arg("custom_static_mods") = std::vector<std::pair<std::string, double>>{},
          py::arg("enzyme_code") = 0,
          py::arg("ext_shard_idx") = 0,
          py::arg("ext_n_shards") = 1,
          py::arg("displaced_decoys") = false,
          py::kw_only(), py::arg("_partitions") = nullptr, py::arg("decoy_seed") = 0ULL,
          py::call_guard<py::gil_scoped_release>());

    m.def("extract_tmt_reporters_cpp", [](
              const SpectraRun& run,
              py::array_t<int32_t, py::array::c_style | py::array::forcecast> spec_indices,
              py::array_t<double, py::array::c_style | py::array::forcecast> rep_mzs,
              double tol_ppm,
              double tol_da_cap,
              int n_threads
          ) {
              const py::ssize_t n_h = spec_indices.size();
              const py::ssize_t n_ch = rep_mzs.size();
              py::array_t<double> out({n_h, n_ch});
              double* op = out.mutable_data();
              const int32_t* sp = spec_indices.data();
              const double* rmz = rep_mzs.data();
              const double* mz = run.mz.data();
              const float* inten = run.intensity.data();
              const int64_t* off = run.offsets.data();
              const int64_t n_spec = run.n_spectra;
              {
                  py::gil_scoped_release rel;
                  // Build MS2 -> linked MS3 child index strictly when linked MS3 (SPS-MS3) scans exist.
                  std::vector<std::vector<int32_t>> ms3_children;
                  bool has_ms3 = false;
                  if (run.parent_spec_idx.size() == static_cast<size_t>(n_spec)) {
                      for (int64_t j = 0; j < n_spec; ++j) {
                          int32_t p = run.parent_spec_idx[static_cast<size_t>(j)];
                          if (run.ms_level[static_cast<size_t>(j)] == 3 && p >= 0 && p < n_spec) {
                              if (!has_ms3) {
                                  ms3_children.resize(static_cast<size_t>(n_spec));
                                  has_ms3 = true;
                              }
                              ms3_children[static_cast<size_t>(p)].push_back(static_cast<int32_t>(j));
                          }
                      }
                  }
                  auto accum_spec = [&](int32_t s_idx, double* row) {
                      const int64_t lo = off[s_idx];
                      const int64_t hi = off[s_idx + 1];
                      for (py::ssize_t c = 0; c < n_ch; ++c) {
                          const double target = rmz[c];
                          const double tol = std::min(tol_da_cap, target * tol_ppm * 1e-6);
                          const double* it = std::lower_bound(mz + lo, mz + hi, target - tol);
                          double sum_i = 0.0;
                          for (; it < mz + hi && *it <= target + tol; ++it) {
                              sum_i += static_cast<double>(inten[it - mz]);
                          }
                          row[c] += sum_i;
                      }
                  };
#ifdef _OPENMP
                  int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
                  #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1 && n_h > 256)
#else
                  (void)n_threads;
#endif
                  for (py::ssize_t i = 0; i < n_h; ++i) {
                      double* row = op + i * n_ch;
                      for (py::ssize_t c = 0; c < n_ch; ++c) row[c] = 0.0;
                      const int32_t si = sp[i];
                      if (si < 0 || si >= n_spec) continue;
                      if (has_ms3 && !ms3_children[static_cast<size_t>(si)].empty()) {
                          for (int32_t c_idx : ms3_children[static_cast<size_t>(si)]) {
                              accum_spec(c_idx, row);
                          }
                      } else {
                          accum_spec(si, row);
                      }
                  }
              }
              return out;
          },
          py::arg("run"), py::arg("spec_indices"), py::arg("rep_mzs"),
          py::arg("tol_ppm") = 20.0, py::arg("tol_da_cap") = 0.0025, py::arg("n_threads") = 0);
    m.def("analytical_irt", &analytical_irt);
    // Analytical retention index and BLAKE2b-64 of many strings at once.
    m.def("analytical_irts", [](const std::vector<std::string>& seqs) {
        py::array_t<double> out(static_cast<py::ssize_t>(seqs.size()));
        double* o = out.mutable_data();
        py::gil_scoped_release rel;
        for (size_t i = 0; i < seqs.size(); ++i) o[i] = analytical_irt(seqs[i]);
        return out;
    });
    m.def("blake2b_64", [](const std::vector<std::string>& texts) {
        py::array_t<uint64_t> out(static_cast<py::ssize_t>(texts.size()));
        uint64_t* o = out.mutable_data();
        py::gil_scoped_release rel;
        for (size_t i = 0; i < texts.size(); ++i) o[i] = blake2b_64(texts[i]);
        return out;
    });

    // Weighted parsimony. Returns the group of every peptide and the member proteins of every group (values, offsets).
    m.def("infer_protein_groups", [](
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> offset, py::array_t<int32_t, py::array::c_style | py::array::forcecast> protein,
        py::array_t<double, py::array::c_style | py::array::forcecast> weight, py::array_t<uint64_t, py::array::c_style | py::array::forcecast> protein_hash,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> name_rank, const std::vector<int32_t>& observed
    ) {
        PeptideProteinMap map;
        map.n_peptides = static_cast<int64_t>(offset.size()) - 1;
        map.n_proteins = static_cast<int32_t>(name_rank.size());
        if (map.n_peptides < 0 || offset.at(0) != 0 || offset.at(map.n_peptides) != protein.size() || weight.size() != map.n_peptides || protein_hash.size() != name_rank.size())
            throw std::invalid_argument("infer_protein_groups: array lengths do not agree");
        map.offset = offset.data(); map.protein = protein.data(); map.weight = weight.data(); map.protein_hash = protein_hash.data(); map.name_rank = name_rank.data();
        for (int64_t p = 0; p < map.n_peptides; ++p) if (map.offset[p + 1] < map.offset[p]) throw std::invalid_argument("infer_protein_groups: offsets must not decrease");
        for (py::ssize_t q = 0; q < protein.size(); ++q) if (map.protein[q] < 0 || map.protein[q] >= map.n_proteins) throw std::out_of_range("infer_protein_groups: unknown protein");
        for (int64_t p = 0; p < map.n_peptides; ++p) if (!(map.weight[p] >= 0.0 && map.weight[p] <= 1.0)) throw std::invalid_argument("infer_protein_groups: weights are probabilities");
        for (size_t i = 0; i < observed.size(); ++i)
            if (observed[i] < 0 || observed[i] >= map.n_peptides || (i > 0 && observed[i] <= observed[i - 1])) throw std::invalid_argument("infer_protein_groups: observed peptides must ascend");
        ProteinGroups g;
        {
            py::gil_scoped_release rel;
            g = infer_protein_groups(map, observed);
        }
        return py::make_tuple(vec_to_np(g.group_of), vec_to_np(g.member), vec_to_np(g.offset));
    }, py::arg("offset"), py::arg("protein"), py::arg("weight"), py::arg("protein_hash"), py::arg("name_rank"), py::arg("observed"));

    // Proteins of every peptide, with those of its likelier neighbours one residue away.
    m.def("share_with_neighbours", [](
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> offset, py::array_t<int32_t, py::array::c_style | py::array::forcecast> protein,
        py::array_t<double, py::array::c_style | py::array::forcecast> weight, py::array_t<double, py::array::c_style | py::array::forcecast> best_score,
        const std::vector<int32_t>& observed, const std::vector<std::string>& sequence, int n_threads
    ) {
        PeptideProteinMap map;
        map.n_peptides = static_cast<int64_t>(offset.size()) - 1;
        if (map.n_peptides < 0 || offset.at(0) != 0 || offset.at(map.n_peptides) != protein.size() || weight.size() != map.n_peptides || best_score.size() != map.n_peptides || sequence.size() != observed.size())
            throw std::invalid_argument("share_with_neighbours: array lengths do not agree");
        map.offset = offset.data(); map.protein = protein.data(); map.weight = weight.data();
        for (int64_t p = 0; p < map.n_peptides; ++p) if (map.offset[p + 1] < map.offset[p]) throw std::invalid_argument("share_with_neighbours: offsets must not decrease");
        for (size_t i = 0; i < observed.size(); ++i)
            if (observed[i] < 0 || observed[i] >= map.n_peptides || (i > 0 && observed[i] <= observed[i - 1])) throw std::invalid_argument("share_with_neighbours: observed peptides must ascend");
        const double* best = best_score.data();
        std::vector<int64_t> new_offset;
        std::vector<int32_t> new_protein;
        {
            py::gil_scoped_release rel;
            const auto gained = proteins_of_neighbours(map, observed, sequence, best, n_threads);
            new_offset.reserve(static_cast<size_t>(map.n_peptides) + 1);
            new_protein.reserve(static_cast<size_t>(map.offset[map.n_peptides]));
            new_offset.push_back(0);
            size_t next = 0;
            for (int64_t p = 0; p < map.n_peptides; ++p) {
                const std::vector<int32_t>* more = nullptr;
                if (next < observed.size() && observed[next] == p) more = &gained[next++];
                if (more != nullptr && !more->empty()) new_protein.insert(new_protein.end(), more->begin(), more->end());
                else new_protein.insert(new_protein.end(), map.protein + map.offset[p], map.protein + map.offset[p + 1]);
                new_offset.push_back(static_cast<int64_t>(new_protein.size()));
            }
        }
        return py::make_tuple(vec_to_np(new_offset), vec_to_np(new_protein));
    }, py::arg("offset"), py::arg("protein"), py::arg("weight"), py::arg("best_score"), py::arg("observed"), py::arg("sequence"), py::arg("n_threads") = 1);

    // Evidence of every group and decoy rank with an observed peptide. Rows are sorted by peptide.
    m.def("protein_group_evidence", [](
        const std::vector<int32_t>& group_of, const std::vector<int32_t>& member, const std::vector<int64_t>& offset,
        py::array_t<double, py::array::c_style | py::array::forcecast> weight, py::array_t<int32_t, py::array::c_style | py::array::forcecast> peptide,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> rank, py::array_t<double, py::array::c_style | py::array::forcecast> score,
        std::optional<py::array_t<double, py::array::c_style | py::array::forcecast>> bayes_factor, int n_decoys,
        const std::array<double, 8>& node, const std::array<double, 8>& node_weight, int n_threads
    ) {
        const int64_t n = static_cast<int64_t>(peptide.size());
        if (offset.empty() || weight.size() != static_cast<py::ssize_t>(group_of.size()) || rank.size() != n || score.size() != n || (bayes_factor && bayes_factor->size() != n) || n_decoys < 0)
            throw std::invalid_argument("protein_group_evidence: array lengths do not agree");
        for (int64_t i = 0; i < n; ++i)
            if (peptide.at(i) < 0 || static_cast<size_t>(peptide.at(i)) >= group_of.size() || (i > 0 && peptide.at(i) < peptide.at(i - 1))) throw std::invalid_argument("protein_group_evidence: rows must be sorted by peptide");
        const ProteinGroups g{member, offset, group_of};
        for (int32_t v : group_of) if (v < -1 || v >= g.size()) throw std::out_of_range("protein_group_evidence: unknown group");
        if (offset[0] != 0 || offset.back() != static_cast<int64_t>(member.size())) throw std::invalid_argument("protein_group_evidence: invalid group offsets");
        for (size_t k = 1; k < offset.size(); ++k) if (offset[k] < offset[k - 1]) throw std::invalid_argument("protein_group_evidence: group offsets must not decrease");
        for (int k = 0; k < 8; ++k) {
            if (!std::isfinite(node[k]) || node[k] <= 0.0 || node[k] >= 1.0) throw std::invalid_argument("protein_group_evidence: quadrature nodes must lie in (0, 1)");
            if (!std::isfinite(node_weight[k]) || node_weight[k] <= 0.0) throw std::invalid_argument("protein_group_evidence: quadrature weights must be positive");
        }
        const double* bf = bayes_factor ? bayes_factor->data() : nullptr;
        if (bf != nullptr) {
            for (int64_t i = 0; i < n; ++i) if (!std::isfinite(bf[i]) || bf[i] < 0.0) throw std::invalid_argument("protein_group_evidence: bayes_factor must be finite and non-negative");
        }
        GroupEvidence e;
        {
            py::gil_scoped_release rel;
            e = protein_group_evidence(g, weight.data(), n, peptide.data(), rank.data(), score.data(), bf, n_decoys, node, node_weight, n_threads);
        }
        return py::make_tuple(vec_to_np(e.group), vec_to_np(e.rank), vec_to_np(e.n_observed), vec_to_np(e.n_peptides), vec_to_np(e.score));
    }, py::arg("group_of"), py::arg("member"), py::arg("offset"), py::arg("weight"), py::arg("peptide"), py::arg("rank"), py::arg("score"), py::arg("bayes_factor").none(true),
       py::arg("n_decoys"), py::arg("node"), py::arg("node_weight"), py::arg("n_threads") = 1);

    // Use native single precision only when the shortest float conversion is available.
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    m.attr("tsv_single") = true;
#else
    m.attr("tsv_single") = false;
#endif
    // Prior log odds of every peptide from the other peptides of its proteins (prior_core.hpp), the law of the rates and the number of sweeps.
    m.def("protein_prior", [](ArrC<int64_t> offset, ArrC<int32_t> protein, ArrC<double> factor, ArrC<int64_t> searched, int64_t n_searched, int n_threads) {
        const int64_t n = factor.size();
        if (searched.size() > static_cast<py::ssize_t>(std::numeric_limits<int32_t>::max()))
            throw std::invalid_argument("protein_prior: too many proteins");
        const int32_t n_proteins = static_cast<int32_t>(searched.size());
        if (n_searched < 0) throw std::invalid_argument("protein_prior: n_searched must not be negative");
        if (offset.size() != n + 1 || offset.at(0) != 0 || offset.at(n) != protein.size())
            throw std::invalid_argument("protein_prior: one offset more than peptides");
        for (int64_t i = 0; i < n; ++i) {
            if (offset.at(i + 1) < offset.at(i)) throw std::invalid_argument("protein_prior: offsets must not decrease");
            if (!(factor.at(i) >= 0.0) || !std::isfinite(factor.at(i)))
                throw std::invalid_argument("protein_prior: Bayes factors must be finite and not negative");
        }
        for (int32_t g = 0; g < n_proteins; ++g) {
            if (searched.at(g) < 0) throw std::invalid_argument("protein_prior: searched counts must not be negative");
        }
        for (py::ssize_t i = 0; i < protein.size(); ++i)
            if (protein.at(i) < 0 || protein.at(i) >= n_proteins) throw std::out_of_range("protein_prior: unknown protein");
        ProteinPrior r;
        const int64_t* o = offset.data(); const int32_t* p = protein.data(); const double* f = factor.data(); const int64_t* s = searched.data();
        { py::gil_scoped_release rel; r = protein_prior(n, o, p, f, n_proteins, s, n_searched, n_threads); }
        return py::make_tuple(vec_to_np(r.log_odds), vec_to_np(r.law.rate), vec_to_np(r.law.law), r.sweeps);
    }, py::arg("offset"), py::arg("protein"), py::arg("factor"), py::arg("searched"), py::arg("n_searched"), py::arg("n_threads") = 1);

    // Log likelihood ratio of a score, true against false (prior_core.hpp): knots and the slope beyond them.
    m.def("score_ratio", [](ArrC<double> score, ArrC<uint8_t> is_target, ArrC<double> log_odds, double m_decoys, bool single) {
        const int64_t n = score.size();
        if (is_target.size() != n || log_odds.size() != n || !(m_decoys > 0.0) || !std::isfinite(m_decoys))
            throw std::invalid_argument("score_ratio: invalid lengths or decoy ratio");
        for (int64_t i = 0; i < n; ++i)
            if (!std::isfinite(score.at(i)) || !std::isfinite(log_odds.at(i)))
                throw std::invalid_argument("score_ratio: scores and prior odds must be finite");
        ScoreRatio r;
        const double* s = score.data(); const uint8_t* t = is_target.data(); const double* o = log_odds.data();
        { py::gil_scoped_release rel; r = score_ratio(n, s, t, o, m_decoys, single); }
        return py::make_tuple(vec_to_np(r.score), vec_to_np(r.log_ratio), r.slope);
    }, py::arg("score"), py::arg("is_target"), py::arg("log_odds"), py::arg("m_decoys"), py::arg("single"));

    // Prior log odds of every precursor in every run from its protein there and from its target in the other runs (runs_core.hpp).
    const auto of_one_run = [](const RunsPrior& prior, const ArrC<double>& protein, const ArrC<double>& ratio, const ArrC<uint8_t>& searched) {
        const int64_t n = prior.size();
        if (protein.size() != n || ratio.size() != n || searched.size() != n) throw std::invalid_argument("RunsPrior: one value for every precursor expected");
        const double* p = protein.data(); const double* l = ratio.data();
        for (int64_t i = 0; i < n; ++i) if (!std::isfinite(p[i]) || !(l[i] <= 700.0)) throw std::invalid_argument("RunsPrior: log odds must be finite, log ratios at most 700");
    };
    py::class_<RunsPrior>(m, "RunsPrior")
        .def(py::init<int64_t>(), py::arg("n_precursors"))
        .def("add", [of_one_run](RunsPrior& self, ArrC<double> protein, ArrC<double> ratio, ArrC<uint8_t> searched, int n_threads) {
            of_one_run(self, protein, ratio, searched);
            const double* p = protein.data(); const double* l = ratio.data(); const uint8_t* s = searched.data();
            py::gil_scoped_release rel;
            self.add(p, l, s, n_threads);
        }, py::arg("protein"), py::arg("ratio"), py::arg("searched"), py::arg("n_threads") = 1)
        .def("learn", &RunsPrior::learn, py::arg("n_threads") = 1, py::call_guard<py::gil_scoped_release>())
        .def("log_odds", [of_one_run](const RunsPrior& self, ArrC<double> protein, ArrC<double> ratio, ArrC<uint8_t> searched, int n_threads) {
            of_one_run(self, protein, ratio, searched);
            const double* p = protein.data(); const double* l = ratio.data(); const uint8_t* s = searched.data();
            std::vector<double> r;
            { py::gil_scoped_release rel; r = self.log_odds(p, l, s, n_threads); }
            return vec_to_np(r);
        }, py::arg("protein"), py::arg("ratio"), py::arg("searched"), py::arg("n_threads") = 1)
        .def_property_readonly("effect", [](const RunsPrior& self) { return vec_to_np(self.effect); })
        .def_property_readonly("law", [](const RunsPrior& self) { return vec_to_np(self.law); });

    m.def("tsv_page_rows", [](int n_threads) {
        return kTsvBlock * (n_threads > 0 ? n_threads : omp_max_threads());
    });
    // One page, with an optional header. Reject a page before writing it if any
    // text needs quoting or a column is unsupported. Keep the arrays and text
    // owners alive until the last byte in the page has been written.
    m.def("write_tsv", [](int fd, const std::vector<std::string>& names, const py::list& columns,
                          int64_t n_rows, int n_threads, bool header, [[maybe_unused]] double upper) {
        if (names.size() != columns.size()) throw std::invalid_argument("write_tsv: one name per column");
        const auto plain = [](std::string_view s) { return s.find_first_of("\t\"\n\r") == std::string_view::npos; };
        for (const auto& s : names) if (!plain(s)) return false;
        std::vector<TextColumn> table(columns.size());
        std::vector<py::object> alive;
        for (size_t c = 0; c < table.size(); ++c) {
            TextColumn& k = table[c];
            const py::object column = columns[c];
            if (py::isinstance<py::list>(column)) {
                const py::list texts = column.cast<py::list>();
                if (static_cast<int64_t>(texts.size()) != n_rows) throw std::invalid_argument("write_tsv: column lengths differ");
                k.kind = TextColumn::Kind::text;
                k.texts.reserve(texts.size());
                for (const py::handle& t : texts) {
                    Py_ssize_t len = 0;
                    const char* p = PyUnicode_Check(t.ptr()) ? PyUnicode_AsUTF8AndSize(t.ptr(), &len) : nullptr;
                    if (p == nullptr) { PyErr_Clear(); return false; }
                    const std::string_view s(p, static_cast<size_t>(len));
                    if (!plain(s)) return false;
                    k.texts.push_back(s);
                }
                alive.push_back(texts);
                continue;
            }
            const py::array a = py::array::ensure(column, py::array::c_style);
            if (!a || a.ndim() != 1 || static_cast<int64_t>(a.size()) != n_rows) throw std::invalid_argument("write_tsv: column lengths differ");
            const char kind = a.dtype().kind();
            if (kind == 'f' && a.itemsize() == 8) k.kind = TextColumn::Kind::f64;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
            else if (kind == 'f' && a.itemsize() == 4 && upper > 0. && a.dtype().equal(py::dtype::of<float>())) {
                k.kind = TextColumn::Kind::f32;
                k.upper = upper;
            }
#endif
            else if (kind == 'b') k.kind = TextColumn::Kind::boolean;
            else if (kind == 'i' || (kind == 'u' && a.itemsize() < 8)) {
                const auto v = py::array_t<int64_t, py::array::c_style | py::array::forcecast>::ensure(a);
                k.integers.assign(v.data(), v.data() + v.size());
            } else return false;
            k.data = a.data();
            alive.push_back(a);
        }
        std::string head;
        for (size_t c = 0; c < names.size(); ++c) { if (c > 0) head += '\t'; head += names[c]; }
        head += '\n';
        bool ok = true;
        const auto put = [&](const std::string& s) {
            size_t done = 0;
            while (ok && done < s.size()) {
                const auto n = ::write(fd, s.data() + done, s.size() - done);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) ok = false; else done += static_cast<size_t>(n);
            }
        };
        {
            py::gil_scoped_release rel;
            if (header) put(head);
            format_table(table, n_rows, n_threads > 0 ? n_threads : omp_max_threads(), put);
        }
        if (!ok) throw std::runtime_error("write_tsv: could not write the file");
        return true;
    }, py::arg("fd"), py::arg("names"), py::arg("columns"), py::arg("n_rows"), py::arg("n_threads"),
       py::arg("header") = true, py::arg("float32_upper") = 0.);
    m.def("featurize_peptides_rt", [](const std::vector<std::string>& seqs, int n_threads) {
        py::ssize_t n = static_cast<py::ssize_t>(seqs.size());
        py::array_t<double> arr({n, py::ssize_t(257)});
        if (n > 0) {
            double* ptr = arr.mutable_data();
            py::gil_scoped_release rel;
            featurize_peptides_rt_seq(seqs, ptr, n_threads);
        }
        return arr;
    }, py::arg("seqs"), py::arg("n_threads") = 0);
    m.def("averagine_envelope3", &averagine_envelope3);

    py::class_<ResidueMasses>(m, "ResidueMasses")
        .def(py::init([](bool carbamidomethyl) { return ResidueMasses{aa_mass_table(carbamidomethyl), 0.0, 0.0}; }), py::arg("carbamidomethyl"));
    py::class_<FragmentTolerance>(m, "FragmentTolerance")
        .def(py::init([](double ppm, double da, double shift_ppm, double shift_da) { return FragmentTolerance{ppm, da, shift_ppm, shift_da}; }),
             py::arg("ppm"), py::arg("da"), py::arg("shift_ppm"), py::arg("shift_da"));
    py::class_<MatchTable>(m, "MatchTable")
        .def(py::init([](ArrC<int32_t> spec_idx, const std::vector<std::string>& sequences, ArrC<int32_t> charge,
                         py::array_t<int16_t, py::array::c_style | py::array::forcecast> mod_pos,
                         py::array_t<double, py::array::c_style | py::array::forcecast> mod_mass,
                         std::optional<py::array_t<double, py::array::c_style | py::array::forcecast>> mod_move) {
            std::vector<int32_t> sp(spec_idx.data(), spec_idx.data() + spec_idx.size());
            std::vector<int32_t> ch(charge.data(), charge.data() + charge.size());
            return MatchTable(sp, sequences, ch, mod_pos, mod_mass, mod_move);
        }), py::arg("spec_idx"), py::arg("sequences"), py::arg("charge"), py::arg("mod_pos"), py::arg("mod_mass"), py::arg("mod_move").none(true) = py::none())
        .def(py::init<const std::vector<int32_t>&, const std::vector<std::string>&, const std::vector<int32_t>&,
                      py::array_t<int16_t, py::array::c_style | py::array::forcecast>, py::array_t<double, py::array::c_style | py::array::forcecast>,
                      std::optional<py::array_t<double, py::array::c_style | py::array::forcecast>>>(),
             py::arg("spec_idx"), py::arg("sequences"), py::arg("charge"), py::arg("mod_pos"), py::arg("mod_mass"), py::arg("mod_move").none(true) = py::none())
        .def("__len__", [](const MatchTable& t) { return t.spec.size(); });
    py::class_<Unmixed>(m, "Unmixed")
        .def(py::init([](const SpectraRun& run, const std::vector<int32_t>& spec_idx, const std::vector<int32_t>& charge, const std::vector<double>& precursor_mz) {
            // Given queries against all peaks of their spectra.
            if (charge.size() != spec_idx.size() || precursor_mz.size() != spec_idx.size()) throw std::invalid_argument("Unmixed: columns differ in length");
            Unmixed u;
            u.claimed.assign(run.mz.size(), 0);
            u.left.assign(static_cast<size_t>(run.n_spectra), 1.0f);
            for (size_t i = 0; i < spec_idx.size(); ++i) {
                if (spec_idx[i] < 0 || spec_idx[i] >= run.n_spectra) throw std::out_of_range("Unmixed: no such spectrum");
                if (i > 0 && spec_idx[i] < spec_idx[i - 1]) throw std::invalid_argument("Unmixed: queries must be ordered by spectrum");
                u.queries.push_back({spec_idx[i], charge[i], precursor_mz[i]});
            }
            return u;
        }), py::arg("run"), py::arg("spec_idx"), py::arg("charge"), py::arg("precursor_mz"))
        .def("__len__", [](const Unmixed& u) { return u.queries.size(); })
        .def("queries", [](const Unmixed& u) {
            const size_t n = u.queries.size();
            py::array_t<int32_t> spec(n), charge(n);
            py::array_t<double> mz(n);
            for (size_t i = 0; i < n; ++i) { spec.mutable_at(i) = u.queries[i].spec_idx; charge.mutable_at(i) = u.queries[i].charge; mz.mutable_at(i) = u.queries[i].precursor_mz; }
            return py::make_tuple(spec, charge, mz);
        })
        .def("only", [](const Unmixed& u, ArrC<uint8_t> keep) {
            if (static_cast<size_t>(keep.size()) != u.queries.size()) throw std::invalid_argument("Unmixed.only: one mark per query");
            Unmixed v;
            v.claimed = u.claimed; v.left = u.left;
            for (size_t i = 0; i < u.queries.size(); ++i) if (keep.data()[i]) v.queries.push_back(u.queries[i]);
            return v;
        })
        .def("left", [](const Unmixed& u) { return vec_to_np(u.left); })
        .def("claimed", [](const Unmixed& u) { return vec_to_np(u.claimed); });

    m.def("unmix_spectra", [](const SpectraRun& run, const MatchTable& confident, const ResidueMasses& masses, const FragmentTolerance& tol,
                              double survey_shift_ppm, double survey_tol_ppm, bool phospho_losses, int n_threads) {
        const MatchBatch b = confident.view(run);
        UnmixOptions opt;
        opt.phospho_losses = phospho_losses;
        py::gil_scoped_release rel;
        return unmix_spectra(run, b, masses, tol, survey_shift_ppm, survey_tol_ppm, opt, n_threads);
    }, py::arg("run"), py::arg("confident"), py::arg("masses"), py::arg("tol"), py::arg("survey_shift_ppm"), py::arg("survey_tol_ppm"),
       py::arg("phospho_losses") = false, py::arg("n_threads") = 0);

    m.def("precursor_share", [](const SpectraRun& run, py::array_t<int32_t, py::array::c_style | py::array::forcecast> spec_idx,
                                py::array_t<double, py::array::c_style | py::array::forcecast> mono_mz,
                                py::array_t<int32_t, py::array::c_style | py::array::forcecast> charge, double survey_tol_ppm, int n_threads) {
        if (mono_mz.size() != spec_idx.size() || charge.size() != spec_idx.size()) throw std::invalid_argument("precursor_share: column lengths differ");
        const int32_t* s_ptr = spec_idx.data();
        const int32_t* z_ptr = charge.data();
        for (py::ssize_t i = 0; i < spec_idx.size(); ++i) {
            if (s_ptr[i] < 0 || s_ptr[i] >= run.n_spectra) throw std::out_of_range("precursor_share: spectrum index outside the run");
            if (z_ptr[i] <= 0) throw std::invalid_argument("precursor_share: charge must be positive");
        }
        py::array_t<float> out(spec_idx.size());
        float* o = out.mutable_data();
        {
            py::gil_scoped_release rel;
            precursor_share_cpp(run, static_cast<int64_t>(spec_idx.size()), spec_idx.data(), mono_mz.data(), charge.data(), survey_tol_ppm, UnmixOptions{}.default_half_width, o, n_threads);
        }
        return out;
    }, py::arg("run"), py::arg("spec_idx"), py::arg("mono_mz"), py::arg("charge"), py::arg("survey_tol_ppm"), py::arg("n_threads") = 0);

    m.def("intensity_between", [](const SpectraRun& run, py::array_t<int32_t, py::array::c_style | py::array::forcecast> spec_idx,
                                  py::array_t<double, py::array::c_style | py::array::forcecast> lo, py::array_t<double, py::array::c_style | py::array::forcecast> hi, int n_threads) {
        if (lo.ndim() != 2 || hi.ndim() != 2 || lo.shape(0) != spec_idx.size() || hi.shape(0) != lo.shape(0) || hi.shape(1) != lo.shape(1)) throw std::invalid_argument("intensity_between: column lengths differ");
        for (py::ssize_t i = 0; i < spec_idx.size(); ++i) if (spec_idx.data()[i] < 0 || spec_idx.data()[i] >= run.n_spectra) throw std::out_of_range("intensity_between: spectrum index outside the run");
        py::array_t<double> out({lo.shape(0), lo.shape(1)});
        double* o = out.mutable_data();
        {
            py::gil_scoped_release rel;
            intensity_between(run, lo.shape(0), spec_idx.data(), lo.shape(1), lo.data(), hi.data(), o, n_threads);
        }
        return out;
    }, py::arg("run"), py::arg("spec_idx"), py::arg("lo"), py::arg("hi"), py::arg("n_threads") = 0);

    m.def("window_signals", [](const SpectraRun& run, py::array_t<int32_t, py::array::c_style | py::array::forcecast> spec_idx,
                               py::array_t<double, py::array::c_style | py::array::forcecast> mono_mz,
                               py::array_t<int32_t, py::array::c_style | py::array::forcecast> charge, double survey_tol_ppm, int n_threads) {
        if (mono_mz.size() != spec_idx.size() || charge.size() != spec_idx.size()) throw std::invalid_argument("window_signals: column lengths differ");
        for (py::ssize_t i = 0; i < spec_idx.size(); ++i) {
            if (spec_idx.data()[i] < 0 || spec_idx.data()[i] >= run.n_spectra) throw std::out_of_range("window_signals: spectrum index outside the run");
            if (charge.data()[i] <= 0) throw std::invalid_argument("window_signals: charge must be positive");
        }
        py::array_t<double> out({spec_idx.size(), static_cast<py::ssize_t>(3)});
        double* o = out.mutable_data();
        {
            py::gil_scoped_release rel;
            window_signals(run, spec_idx.size(), spec_idx.data(), mono_mz.data(), charge.data(), survey_tol_ppm, UnmixOptions{}.default_half_width, o, n_threads);
        }
        return out;
    }, py::arg("run"), py::arg("spec_idx"), py::arg("mono_mz"), py::arg("charge"), py::arg("survey_tol_ppm"), py::arg("n_threads") = 0);

    m.def("unclaimed_spectra", [](const SpectraRun& run, const std::vector<int32_t>& spec_idx, const Unmixed& unmixed) {
        if (unmixed.claimed.size() != run.mz.size()) throw std::invalid_argument("unclaimed_spectra: unmixed claims do not match run peak count");
        for (int32_t s : spec_idx) if (s < 0 || s >= run.n_spectra) throw std::out_of_range("unclaimed_spectra: spectrum index outside the run");
        return unclaimed_spectra(run, spec_idx, unmixed.claimed.data());
    }, py::arg("run"), py::arg("spec_idx"), py::arg("unmixed"));

    py::class_<SpectrumModels>(m, "SpectrumModels")
        .def("agreement", [](const SpectrumModels& s, const SpectraRun& run, const MatchTable& matches,
                             py::array_t<int32_t, py::array::c_style | py::array::forcecast> fold, const Unmixed* unmixed, int n_threads) {
            const MatchBatch b = matches.view(run);
            if (fold.size() != b.n) throw std::invalid_argument("agreement: column lengths differ");
            if (unmixed && unmixed->claimed.size() != run.mz.size()) throw std::invalid_argument("agreement: unmixed claims do not match run peak count");
            for (py::ssize_t i = 0; i < fold.size(); ++i) if (fold.at(i) < 0 || fold.at(i) >= static_cast<int32_t>(s.folds.size())) throw std::out_of_range("agreement: unknown fold");
            py::array_t<float> out({static_cast<py::ssize_t>(b.n), static_cast<py::ssize_t>(spectrum_model::kMeasures)});
            float* o = out.mutable_data();
            {
                py::gil_scoped_release rel;
                spectrum_model::agreement(run, b, s.folds, fold.data(), unmixed ? unmixed->claimed.data() : nullptr, s.masses, s.tol, s.mz_lo, s.mz_hi, o, n_threads);
            }
            return out;
        }, py::arg("run"), py::arg("matches"), py::arg("fold"), py::arg("unmixed").none(true) = py::none(), py::arg("n_threads") = 0)
        .def_readonly("mz_lo", &SpectrumModels::mz_lo)
        .def_readonly("mz_hi", &SpectrumModels::mz_hi)
        .def("predict_strongest", [](const SpectrumModels& s, const MatchTable& t, py::array_t<int32_t, py::array::c_style | py::array::forcecast> fold, double lo, double hi, int top, int n_threads) {
            const MatchBatch b = t.columns();
            if (fold.size() != b.n) throw std::invalid_argument("predict_strongest: column lengths differ");
            if (top < 1 || top > 4096 || !std::isfinite(lo) || !std::isfinite(hi)) throw std::invalid_argument("predict_strongest: top in [1, 4096] and finite m/z bounds required");
            for (int64_t i = 0; i < b.n; ++i) if (fold.at(i) < 0 || fold.at(i) >= static_cast<int32_t>(s.folds.size())) throw std::out_of_range("predict_strongest: no such model");
            const std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(b.n), static_cast<py::ssize_t>(top)};
            py::array_t<float> share(shape);
            py::array_t<int32_t> code(shape);
            float* ps = share.mutable_data(); int32_t* pc = code.mutable_data(); const int32_t* pf = fold.data();
            {
                py::gil_scoped_release rel;
                spectrum_model::predict_strongest(b, s.folds, pf, s.masses, lo, hi, top, ps, pc, n_threads);
            }
            return py::make_tuple(share, code);
        }, py::arg("peptides"), py::arg("fold"), py::arg("lo"), py::arg("hi"), py::arg("top"), py::arg("n_threads") = 0)
        // Where the phosphates of matches sit (site_model.hpp). `k`: phosphates per match; the matches themselves come without them.
        .def("site_fragments", [](const SpectrumModels& s, const SpectraRun& run, const MatchTable& matches, ArrC<int32_t> k, ArrC<int32_t> fold, const Unmixed* unmixed, int64_t limit, int n_threads) {
            const MatchBatch b = matches.view(run);
            s.check_sites(run, b, k, fold, unmixed, limit);
            site_model::SharedFragments f;
            {
                py::gil_scoped_release rel;
                f = site_model::shared_fragments(run, b, k.data(), static_cast<size_t>(limit), unmixed ? unmixed->claimed.data() : nullptr, s.folds, fold.data(), s.masses, s.tol, s.mz_lo, s.mz_hi, n_threads);
            }
            return py::make_tuple(vec_to_np(f.expected), vec_to_np(f.seen), vec_to_np(f.height), vec_to_np(f.error), vec_to_np(f.chance));
        }, py::arg("run"), py::arg("matches"), py::arg("k"), py::arg("fold"), py::arg("unmixed").none(true), py::arg("limit"), py::arg("n_threads") = 0)
        .def("site_evidence", [](const SpectrumModels& s, const SpectraRun& run, const MatchTable& matches, ArrC<int32_t> k, ArrC<int32_t> fold, const std::array<double, 6>& curves, int carriers,
                                 const Unmixed* unmixed, int64_t limit, int n_threads) {
            const MatchBatch b = matches.view(run);
            s.check_sites(run, b, k, fold, unmixed, limit);
            if (carriers < 0 || carriers > 2 || !(curves[4] > 0.0) || !(curves[5] > 0.0)) throw std::invalid_argument("site_evidence: unknown carriers or curves without spread");
            const site_model::Curves c{curves[0], curves[1], curves[2], curves[3], curves[4], curves[5]};
            site_model::Evidence e;
            {
                py::gil_scoped_release rel;
                e = site_model::evidence(run, b, k.data(), c, static_cast<site_model::Carriers>(carriers), static_cast<size_t>(limit), unmixed ? unmixed->claimed.data() : nullptr, s.folds, fold.data(),
                                         s.masses, s.tol, s.mz_lo, s.mz_hi, n_threads);
            }
            const py::ssize_t n = static_cast<py::ssize_t>(e.possible.size());
            py::array_t<int16_t> at(std::vector<py::ssize_t>{n, static_cast<py::ssize_t>(e.k)});
            std::copy(e.at.begin(), e.at.end(), at.mutable_data());
            py::array_t<double> sum(std::vector<py::ssize_t>{n, static_cast<py::ssize_t>(site_model::kEvidence)});
            std::copy(e.sum.begin(), e.sum.end(), sum.mutable_data());
            return py::make_tuple(vec_to_np(e.first), at, vec_to_np(e.staying), vec_to_np(e.possible), sum, vec_to_np(e.own_seen), vec_to_np(e.own));
        }, py::arg("run"), py::arg("matches"), py::arg("k"), py::arg("fold"), py::arg("curves"), py::arg("carriers"), py::arg("unmixed").none(true), py::arg("limit"), py::arg("n_threads") = 0)
        // What the spectra say about near relatives of matches (relatives.hpp).
        .def("own_fragments", [](const SpectrumModels& s, const SpectraRun& run, const MatchTable& matches, ArrC<int32_t> fold, const Unmixed* unmixed) {
            const MatchBatch b = matches.view(run);
            s.check_matches(run, b, fold, unmixed);
            relatives::Fragments f;
            {
                py::gil_scoped_release rel;
                const relatives::Exchanges exchanges(s.masses);
                relatives::Weigher w(s.masses, exchanges);
                for (int64_t i = 0; i < b.n; ++i) if (w.load(run, b, i, s.folds, fold.data(), unmixed ? unmixed->claimed.data() : nullptr, s.tol, s.mz_lo, s.mz_hi)) w.show(f);
            }
            return py::make_tuple(vec_to_np(f.expected), vec_to_np(f.seen), vec_to_np(f.height), vec_to_np(f.error), vec_to_np(f.chance));
        }, py::arg("run"), py::arg("matches"), py::arg("fold"), py::arg("unmixed").none(true))
        // One row per match: its number of N and Q; log likelihood ratios to it of itself with one and with two of them turned into acids, of its relatives with one and with two exchanged
        // residues, of the relatives of another peptide (NaN unless `compare`); and how often evolution makes one and two exchanges that the search would take for the match.
        // `mass`: of the precursors as measured, uncharged; `precursor`: shift, spread, share of chance and tolerance of their errors.
        .def("relatives", [](const SpectrumModels& s, const SpectraRun& run, const MatchTable& matches, ArrC<int32_t> fold, ArrC<double> mass, ArrC<uint8_t> compare, const std::array<double, 6>& curves,
                             const std::array<double, 4>& precursor, const std::array<double, 4>& isotope_log_prior, const Unmixed* unmixed, [[maybe_unused]] int n_threads) {
            const MatchBatch b = matches.view(run);
            s.check_matches(run, b, fold, unmixed);
            if (mass.size() != b.n || compare.size() != b.n) throw std::invalid_argument("relatives: one mass and one flag per match");
            if (!(curves[4] > 0.0) || !(curves[5] > 0.0) || !(precursor[1] > 0.0) || !(precursor[2] > 0.0 && precursor[2] < 1.0) || !(precursor[3] > 0.0)) throw std::invalid_argument("relatives: curves or errors without spread");
            const site_model::Curves c{curves[0], curves[1], curves[2], curves[3], curves[4], curves[5]};
            const relatives::PrecursorErrors errors{precursor[0], precursor[1], precursor[2], precursor[3], isotope_log_prior};
            py::array_t<float> out({static_cast<py::ssize_t>(b.n), static_cast<py::ssize_t>(9)});
            float* const o = out.mutable_data();
            const int32_t* pf = fold.data(); const double* pm = mass.data(); const uint8_t* pc = compare.data();
            {
                py::gil_scoped_release rel;
                double heaviest = 0.0;
                for (int64_t i = 0; i < b.n; ++i) heaviest = std::max(heaviest, pm[i] * 1.02 + 4.0);
                const relatives::Exchanges exchanges(s.masses, 2.0 * errors.tol * 1e-6 * heaviest);
                const std::vector<int64_t> another = relatives::another_of_this_length(b);
#ifdef _OPENMP
                #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
                {
                    auto w = std::make_unique<relatives::Weigher>(s.masses, exchanges);
                    auto tile_batch = std::make_unique<spectrum_model::IonBatch>();
                    constexpr int64_t kRelTile = spectrum_model::IonBatch::kTogether;
                    const int64_t n_tiles = (b.n + kRelTile - 1) / kRelTile;
#ifdef _OPENMP
                    #pragma omp for schedule(dynamic, 1)
#endif
                    for (int64_t t_i = 0; t_i < n_tiles; ++t_i) {
                        const int64_t c0 = t_i * kRelTile, c1 = std::min(b.n, c0 + kRelTile);
                        tile_batch->predict(b, c0, c1, s.folds, pf, s.masses, s.mz_lo, s.mz_hi);
                        for (int64_t i = c0; i < c1; ++i) {
                            relatives::Weights r;
                            const int64_t other = pc[i] != 0 ? another[static_cast<size_t>(i)] : -1;
                            if (w->load_from_batch(run, b, i, *tile_batch, static_cast<size_t>(i - c0), pf, unmixed ? unmixed->claimed.data() : nullptr, s.tol))
                                r = w->weigh(pm[i], c, errors, other < 0 ? nullptr : b.residues + b.offset[other]);
                            if (other < 0) r.other = {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
                            const std::array<double, 9> row{static_cast<double>(r.amides), r.acid[0], r.acid[1], r.relative[0], r.relative[1], r.other[0], r.other[1], r.admitted[0], r.admitted[1]};
                            for (size_t k = 0; k < row.size(); ++k) o[9 * i + static_cast<int64_t>(k)] = static_cast<float>(row[k]);
                        }
                    }
                }
            }
            return out;
        }, py::arg("run"), py::arg("matches"), py::arg("fold"), py::arg("mass"), py::arg("compare"), py::arg("curves"), py::arg("precursor"), py::arg("isotope_log_prior"), py::arg("unmixed").none(true), py::arg("n_threads") = 0)
        .def("info", [](const SpectrumModels& s) {
            py::list out;
            for (const auto& m : s.folds) {
                py::dict d;
                d["n_spectra"] = m.n_spectra; d["n_ions"] = m.n_ions; d["n_trees"] = m.report.n_trees; d["cap_hit"] = m.report.cap_hit;
                d["deviance_start"] = m.report.deviance_start; d["deviance_end"] = m.report.deviance_end; d["dispersion"] = m.dispersion;
                d["conv_valid"] = m.spec_conv.valid; d["conv_epochs"] = m.spec_conv.epochs_trained;
                d["conv_angle_tree"] = m.spec_conv.angle_tree; d["conv_angle_end"] = m.spec_conv.angle_end;
                d["attn_valid"] = m.spec_attn.valid; d["attn_alpha"] = m.spec_attn.alpha; d["attn_epochs"] = m.spec_attn.epochs_trained;
                d["attn_angle_start"] = m.spec_attn.angle_start; d["attn_angle_end"] = m.spec_attn.angle_end; d["blend_angle_end"] = m.spec_attn.blend_angle_end;
                out.append(d);
            }
            return out;
        });

    m.def("spec_attn_grad_fd_error", &spec_attn::max_grad_fd_error);

    // One model per fold, trained on the `train` matches outside that fold; `held` marks the families that choose the number of trees.
    m.def("take_spectra", [](const SpectraRun& run, const std::vector<int32_t>& which) {
        for (const int32_t s : which) if (s < 0 || s >= run.n_spectra) throw std::out_of_range("take_spectra: no such spectrum");
        return take_spectra(run, which);
    });
    m.def("join_runs", [](const std::vector<const SpectraRun*>& runs) {
        for (const SpectraRun* r : runs) if (r == nullptr) throw std::invalid_argument("join_runs: a run is missing");
        return join_runs(runs);
    }, py::arg("runs"));

    m.def("elution_spectra", [](const SpectraRun& run, const MatchTable& matches, const ResidueMasses& masses, const FragmentTolerance& tol, double lo, double hi, int reach, double sigma, int n_threads) {
        if (reach < 1 || reach > 1024 || !(sigma > 0.0 && std::isfinite(sigma)) || !std::isfinite(lo) || !std::isfinite(hi)) throw std::invalid_argument("elution_spectra: reach in [1, 1024], finite positive sigma, and finite m/z bounds required");
        const MatchBatch b = matches.view(run);
        ElutionSpectra e;
        { py::gil_scoped_release rel; e = elution_spectra(run, b, masses, tol, lo, hi, reach, sigma, n_threads); }
        py::array_t<float> profile(std::vector<py::ssize_t>{static_cast<py::ssize_t>(b.n), static_cast<py::ssize_t>(2 * reach + 1)});
        std::copy(e.profile.begin(), e.profile.end(), profile.mutable_data());
        return py::make_tuple(std::move(e.spectra), vec_to_np(e.agreement), profile);
    }, py::arg("run"), py::arg("matches"), py::arg("masses"), py::arg("tol"), py::arg("lo"), py::arg("hi"), py::arg("reach"), py::arg("sigma"), py::arg("n_threads") = 0);

    // Regression trees on top of the scores of a simpler model; kept while held-out rows confirm them.
    py::class_<BoostedRegression>(m, "BoostedRegression")
        .def_property_readonly("n_trees", [](const BoostedRegression& r) { return r.report.n_trees; })
        .def_property_readonly("cap_hit", [](const BoostedRegression& r) { return r.report.cap_hit; })
        .def("predict", [](const BoostedRegression& r, ArrC<float> x, ArrC<double> start, int n_threads) {
            if (x.ndim() != 2 || x.shape(1) != r.columns || x.shape(0) != start.size()) throw std::invalid_argument("BoostedRegression: one row of columns per score");
            py::array_t<double> out(start.size());
            std::copy(start.data(), start.data() + start.size(), out.mutable_data());
            double* o = out.mutable_data(); const float* rows = x.data(); const int64_t n = start.size();
            { py::gil_scoped_release rel; add_forest(r.forest, rows, n, r.columns, o, n_threads); }
            return out;
        }, py::arg("x"), py::arg("start"), py::arg("n_threads") = 0);

    py::class_<rt_net::RtConvModel>(m, "RtConvModel")
        .def_readonly("valid", &rt_net::RtConvModel::valid)
        .def_readonly("epochs_trained", &rt_net::RtConvModel::epochs_trained)
        .def_readonly("loss_start", &rt_net::RtConvModel::loss_start)
        .def_readonly("loss_best", &rt_net::RtConvModel::loss_best)
        .def_readonly("y_scale", &rt_net::RtConvModel::y_scale)
        .def("predict_indexed", [](const rt_net::RtConvModel& mdl, const std::vector<std::string>& uniq_seqs,
                                   ArrC<int64_t> inverse, ArrC<float> global_feats, ArrC<double> start, int n_threads) {
            const int64_t n = inverse.size(), n_u = static_cast<int64_t>(uniq_seqs.size());
            if (global_feats.ndim() != 2 || global_feats.shape(0) != n || (mdl.valid && global_feats.shape(1) != mdl.lay.n_global) || start.size() != n)
                throw std::invalid_argument("RtConvModel.predict_indexed: shape mismatch");
            const int64_t* inv = inverse.data();
            for (int64_t i = 0; i < n; ++i) if (inv[i] < 0 || inv[i] >= n_u) throw std::out_of_range("RtConvModel.predict_indexed: inverse out of range");
            const rt_net::TokenBank bank = rt_net::TokenBank::build(uniq_seqs);
            std::vector<double> out;
            { py::gil_scoped_release rel; out = mdl.predict_indexed(bank, inv, static_cast<size_t>(n), global_feats.data(), start.data(), n_threads); }
            return vec_to_np(out);
        }, py::arg("uniq_sequences"), py::arg("inverse"), py::arg("global_feats"), py::arg("start"), py::arg("n_threads") = 1)
        .def("predict", [](const rt_net::RtConvModel& mdl, const std::vector<std::string>& seqs,
                           ArrC<float> global_feats, ArrC<double> start,
                           std::optional<ArrC<int16_t>> mod_pos, std::optional<ArrC<uint8_t>> mod_type, int n_threads) {
            const int64_t n = static_cast<int64_t>(seqs.size());
            if (global_feats.ndim() != 2 || global_feats.shape(0) != n || (mdl.valid && global_feats.shape(1) != mdl.lay.n_global) || start.size() != n)
                throw std::invalid_argument("RtConvModel.predict: shape mismatch");
            if ((mod_pos.has_value() != mod_type.has_value()) || (mod_pos && (mod_pos->ndim() != 2 || mod_pos->shape(0) != n || mod_pos->shape(1) != 2 || mod_type->ndim() != 2 || mod_type->shape(0) != n || mod_type->shape(1) != 2)))
                throw std::invalid_argument("RtConvModel.predict: mod arrays must be n x 2");
            const rt_net::TokenBank bank = rt_net::TokenBank::build(seqs, mod_pos ? mod_pos->data() : nullptr, mod_type ? mod_type->data() : nullptr);
            std::vector<double> out;
            { py::gil_scoped_release rel; out = mdl.predict(bank, global_feats.data(), start.data(), n_threads); }
            return vec_to_np(out);
        }, py::arg("sequences"), py::arg("global_feats"), py::arg("start"), py::arg("mod_pos").none(true) = py::none(), py::arg("mod_type").none(true) = py::none(), py::arg("n_threads") = 1);


    m.def("det_grenander_precursor_tol", [](ArrC<double> abs_err, ArrC<uint8_t> is_target, double pre_sig, int m_decoys, double alpha) {
        if (abs_err.ndim() != 1 || is_target.ndim() != 1 || abs_err.shape(0) != is_target.shape(0))
            throw std::invalid_argument("det_grenander_precursor_tol: 1D shape mismatch");
        double res = 0.0;
        { py::gil_scoped_release rel; res = det_linalg::grenander_precursor_tol(abs_err.data(), is_target.data(), static_cast<size_t>(abs_err.size()), pre_sig, m_decoys, alpha); }
        return res;
    }, py::arg("abs_err"), py::arg("is_target"), py::arg("pre_sig"), py::arg("m_decoys") = 3, py::arg("alpha") = 0.01);

    m.def("det_fit_error_core", [](ArrC<double> error, double window) {
        if (error.ndim() != 1) throw std::invalid_argument("det_fit_error_core: error must be 1D");
        std::tuple<double, double, double> res;
        { py::gil_scoped_release rel; res = det_linalg::fit_error_core(error.data(), static_cast<size_t>(error.size()), window); }
        return py::make_tuple(std::get<0>(res), std::get<1>(res), std::get<2>(res));
    }, py::arg("error"), py::arg("window"));

    m.def("det_matvec_f64", [](ArrC<double> X, ArrC<double> w, double bias, int n_threads) {
        if (X.ndim() != 2 || w.ndim() != 1 || X.shape(1) != w.shape(0))
            throw std::invalid_argument("det_matvec_f64: shape mismatch");
        if (!std::isfinite(bias))
            throw std::invalid_argument("det_matvec_f64: bias must be finite");
        const size_t n = static_cast<size_t>(X.shape(0)), p = static_cast<size_t>(X.shape(1));
        py::array_t<double> out(static_cast<py::ssize_t>(n));
        double* op = out.mutable_data();
        { py::gil_scoped_release rel; det_linalg::matvec_f64(X.data(), n, p, w.data(), bias, op, n_threads); }
        return out;
    }, py::arg("X"), py::arg("w"), py::arg("bias") = 0.0, py::arg("n_threads") = 1);

    m.def("det_fit_ridge_gcv", [](ArrC<double> Z, ArrC<double> y, std::optional<ArrC<double>> weights, int n_threads) {
        if (Z.ndim() != 2 || y.ndim() != 1 || Z.shape(0) != y.shape(0))
            throw std::invalid_argument("det_fit_ridge_gcv: Z/y shape mismatch");
        if (weights && (weights->ndim() != 1 || weights->shape(0) != Z.shape(0)))
            throw std::invalid_argument("det_fit_ridge_gcv: weights length mismatch");
        const size_t n = static_cast<size_t>(Z.shape(0)), p = static_cast<size_t>(Z.shape(1));
        const double* wp = weights ? weights->data() : nullptr;
        std::vector<double> w;
        { py::gil_scoped_release rel; w = det_linalg::fit_ridge_gcv(Z.data(), n, p, y.data(), wp, n_threads); }
        return vec_to_np(w);
    }, py::arg("Z"), py::arg("y"), py::arg("weights").none(true) = py::none(), py::arg("n_threads") = 1);

    m.def("det_fit_huber_ridge", [](ArrC<double> Z, ArrC<double> r, double lam, double sig) {
        if (Z.ndim() != 2 || r.ndim() != 1 || Z.shape(0) != r.shape(0))
            throw std::invalid_argument("det_fit_huber_ridge: Z/r shape mismatch");
        if (!(lam > 0.0 && std::isfinite(lam)) || !(sig > 0.0 && std::isfinite(sig)))
            throw std::invalid_argument("det_fit_huber_ridge: lam and sig must be finite and positive");
        const size_t n = static_cast<size_t>(Z.shape(0)), p = static_cast<size_t>(Z.shape(1));
        std::pair<std::vector<double>, double> res;
        { py::gil_scoped_release rel; res = det_linalg::fit_huber_ridge(Z.data(), n, p, r.data(), lam, sig); }
        return py::make_tuple(vec_to_np(res.first), res.second);
    }, py::arg("Z"), py::arg("r"), py::arg("lam"), py::arg("sig"));

    m.def("fit_rt_conv", [](const std::vector<std::string>& seqs, ArrC<float> global_feats, ArrC<double> target, ArrC<double> start, ArrC<uint8_t> held,
                            std::optional<ArrC<int16_t>> mod_pos, std::optional<ArrC<uint8_t>> mod_type, int epochs, int n_threads) {
        const int64_t n = static_cast<int64_t>(seqs.size());
        if (global_feats.ndim() != 2 || global_feats.shape(0) != n || target.size() != n || start.size() != n || held.size() != n)
            throw std::invalid_argument("fit_rt_conv: array lengths differ");
        if (global_feats.shape(1) < 1)
            throw std::invalid_argument("fit_rt_conv: global_feats must have at least 1 column");
        if (epochs < 1)
            throw std::invalid_argument("fit_rt_conv: epochs must be >= 1");
        if ((mod_pos.has_value() != mod_type.has_value()) || (mod_pos && (mod_pos->ndim() != 2 || mod_pos->shape(0) != n || mod_pos->shape(1) != 2 || mod_type->ndim() != 2 || mod_type->shape(0) != n || mod_type->shape(1) != 2)))
            throw std::invalid_argument("fit_rt_conv: mod arrays must be n x 2");
        const rt_net::TokenBank bank = rt_net::TokenBank::build(seqs, mod_pos ? mod_pos->data() : nullptr, mod_type ? mod_type->data() : nullptr);
        const int n_global = static_cast<int>(global_feats.shape(1));
        rt_net::RtConvModel mdl;
        { py::gil_scoped_release rel; mdl = rt_net::fit_rt_conv(bank, global_feats.data(), n_global, target.data(), start.data(), held.data(), epochs, n_threads); }
        return mdl;
    }, py::arg("sequences"), py::arg("global_feats"), py::arg("target"), py::arg("start"), py::arg("held"),
       py::arg("mod_pos").none(true) = py::none(), py::arg("mod_type").none(true) = py::none(), py::arg("epochs") = 16, py::arg("n_threads") = 1);

    // Exposes analytical vs finite-difference check for tests.
    m.def("_rt_conv_grad_check", [](const std::string& seq, ArrC<float> g_raw, double eps) {
        if (!(eps > 0.0 && std::isfinite(eps))) throw std::invalid_argument("_rt_conv_grad_check: eps must be finite and positive");
        rt_net::RtConvModel m;
        m.lay = rt_net::Layout(static_cast<int>(g_raw.size()));
        m.g_mu.assign(static_cast<size_t>(m.lay.n_global), 0.0f);
        m.g_inv_sd.assign(static_cast<size_t>(m.lay.n_global), 1.0f);
        rt_net::init_weights(m, 0x123456789ABCDEF0ULL);
        const auto bank = rt_net::TokenBank::build({seq});
        rt_net::Scratch sc;
        std::vector<float> grad(m.lay.total, 0.0f), columns(m.lay.total, 0.0f), turned(m.lay.total, 0.0f);
        const int L = bank.off[1];
        (void)m.forward_one(bank.tok.data(), L, g_raw.data(), sc);
        m.change_layout(m.w.data(), columns.data(), true);
        m.backward_one(bank.tok.data(), L, 1.0f, sc, turned.data(), columns.data());
        m.change_layout(turned.data(), grad.data(), false);
        double max_rel = 0.0, max_abs = 0.0;
        // Check a broad deterministic sample spanning every parameter block (embeddings, all 3 convs, head).
        std::vector<size_t> idx;
        for (size_t off : {m.lay.off_aa + 64, m.lay.off_front, m.lay.off_back, m.lay.off_w[0], m.lay.off_b[0],
                           m.lay.off_w[1], m.lay.off_b[1], m.lay.off_w[2], m.lay.off_b[2], m.lay.off_h1, m.lay.off_hb1, m.lay.off_h2, m.lay.off_hb2}) {
            for (size_t k = 0; k < 48 && off + k * 7 < m.lay.total; ++k) idx.push_back(off + k * 7);
        }
        for (size_t p : idx) {
            const float orig = m.w[p];
            m.w[p] = orig + static_cast<float>(eps);
            const double fp = static_cast<double>(m.forward_one(bank.tok.data(), L, g_raw.data(), sc));
            m.w[p] = orig - static_cast<float>(eps);
            const double fm = static_cast<double>(m.forward_one(bank.tok.data(), L, g_raw.data(), sc));
            m.w[p] = orig;
            const double num = (fp - fm) / (2.0 * eps);
            const double ana = static_cast<double>(grad[p]);
            const double err = std::abs(num - ana);
            max_abs = std::max(max_abs, err);
            max_rel = std::max(max_rel, err / std::max(1e-3, std::max(std::abs(num), std::abs(ana))));
        }
        return py::make_tuple(max_abs, max_rel, static_cast<int>(idx.size()));
    }, py::arg("seq"), py::arg("g_raw"), py::arg("eps") = 1e-3);

    m.def("boost_regression", [](ArrC<float> x, ArrC<double> target, ArrC<double> start, ArrC<uint8_t> held, double delta, int n_threads) {
        const int64_t n = target.size();
        if (x.ndim() != 2 || x.shape(0) != n || start.size() != n || held.size() != n) throw std::invalid_argument("boost_regression: column lengths differ");
        if (x.shape(1) < 1) throw std::invalid_argument("boost_regression: x must have at least 1 column");
        if (!(delta > 0.0 && std::isfinite(delta)) || n > std::numeric_limits<int32_t>::max()) throw std::invalid_argument("boost_regression: delta must be finite and positive");
        const int columns = static_cast<int>(x.shape(1));
        std::vector<float> rows[2];
        std::vector<double> goal[2], from[2];
        for (int64_t i = 0; i < n; ++i) {
            if (!std::isfinite(target.data()[i]) || !std::isfinite(start.data()[i])) continue;
            const size_t h = held.data()[i] != 0 ? 1 : 0;
            rows[h].insert(rows[h].end(), x.data() + i * columns, x.data() + (i + 1) * columns);
            goal[h].push_back(target.data()[i]);
            from[h].push_back(start.data()[i]);
        }
        BoostedRegression r;
        r.columns = columns;
        {
            py::gil_scoped_release rel;
            BoostOptions opt;
            opt.step = 50; opt.cap = 1500; opt.learning_rate = 0.1; opt.depth = 6;
            const HuberLoss loss{goal[0].data(), delta, static_cast<int>(goal[0].size())};
            const auto deviances = [&](const std::vector<double>& f) {
                std::vector<double> d(f.size());
                for (size_t k = 0; k < f.size(); ++k) d[k] = loss(f[k] - goal[1][k]);
                return d;
            };
            const HgbModel trees = boost_from(from[0], rows[0].data(), columns, loss, rows[1].data(), from[1], deviances, opt, n_threads, r.report);
            r.forest.prepare(trees, 0, columns);
        }
        return r;
    }, py::arg("x"), py::arg("target"), py::arg("start"), py::arg("held"), py::arg("delta"), py::arg("n_threads") = 0);

    m.def("terminal_hydrophobicity", [](const std::vector<std::string>& seqs) {
        py::array_t<float> out(std::vector<py::ssize_t>{static_cast<py::ssize_t>(seqs.size()), 2 * kEnds});
        terminal_hydrophobicity(seqs, out.mutable_data());
        return out;
    });

    m.def("fragment_mass_errors", [](const SpectraRun& run, const MatchTable& matches, const ResidueMasses& masses, double tol_ppm, double tol_da) {
        if (!(tol_ppm >= 0.0 && std::isfinite(tol_ppm)) || !(tol_da >= 0.0 && std::isfinite(tol_da)))
            throw std::invalid_argument("fragment_mass_errors: tolerances must be finite and non-negative");
        const MatchBatch b = matches.view(run);
        MassErrors e;
        { py::gil_scoped_release rel; e = fragment_mass_errors(run, b, masses, tol_ppm, tol_da); }
        return py::make_tuple(vec_to_np(e.mz), vec_to_np(e.error));
    }, py::arg("run"), py::arg("matches"), py::arg("masses"), py::arg("tol_ppm"), py::arg("tol_da"));

    m.def("ions_of_codes", [](const MatchTable& t, const ResidueMasses& masses, py::array_t<int32_t, py::array::c_style | py::array::forcecast> code, int n_threads) {
        const MatchBatch b = t.columns();
        if (code.ndim() != 2 || code.shape(0) != b.n) throw std::invalid_argument("ions_of_codes: one row of codes per peptide");
        py::array_t<double> mz(std::vector<py::ssize_t>{code.shape(0), code.shape(1)});
        const int32_t* c = code.data(); double* o = mz.mutable_data(); const int top = static_cast<int>(code.shape(1));
        {
            py::gil_scoped_release rel;
            spectrum_model::ions_of_codes(b, masses, c, top, o, n_threads);
        }
        return mz;
    }, py::arg("peptides"), py::arg("masses"), py::arg("codes"), py::arg("n_threads") = 0);

    m.def("fit_spectrum_models", [](const SpectraRun& run, const MatchTable& matches, py::array_t<uint8_t, py::array::c_style | py::array::forcecast> train,
                                    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> held, py::array_t<int32_t, py::array::c_style | py::array::forcecast> fold,
                                    int n_folds, const ResidueMasses& masses, const FragmentTolerance& tol, int n_threads, bool open_sites, bool use_attention) {
        MatchBatch b = matches.view(run);
        b.open_sites = open_sites;
        if (train.size() != b.n || held.size() != b.n || fold.size() != b.n || n_folds < 2) throw std::invalid_argument("fit_spectrum_models: column lengths differ or fewer than two folds");
        SpectrumModels s;
        s.masses = masses;
        s.tol = tol;
        const uint8_t* use = train.data();
        const uint8_t* stop = held.data();
        const int32_t* f = fold.data();
        py::gil_scoped_release rel;
        std::vector<int32_t> all;
        for (int64_t i = 0; i < b.n; ++i) if (use[i] != 0) all.push_back(static_cast<int32_t>(i));
        std::tie(s.mz_lo, s.mz_hi) = spectrum_model::matched_mz_range(run, b, all, masses, tol, n_threads);
        BoostOptions trees;
        trees.cap = 100;            // a start for the network, which learns the rest better and faster
        std::vector<spectrum_model::PendingAttnFit> pending(static_cast<size_t>(use_attention ? n_folds : 0));
        for (int k = 0; k < n_folds; ++k) {
            std::vector<int32_t> fit, check;
            for (int32_t i : all) if (f[i] != k) (stop[i] != 0 ? check : fit).push_back(i);
            s.folds.push_back(spectrum_model::fit(
                run, b, fit, check, masses, tol, s.mz_lo, s.mz_hi, trees, n_threads, use_attention,
                use_attention ? &pending[static_cast<size_t>(k)] : nullptr));
        }
        if (use_attention) {
            const int eff_t = std::max(1, n_threads);
            for (int k = 0; k < n_folds; ++k) {
                auto& pk = pending[static_cast<size_t>(k)];
                if (pk.ready) s.folds[static_cast<size_t>(k)].spec_attn = spec_attn::fit_spec_attn(pk.ds_tr, pk.ds_va, pk.p_ref_val, eff_t);
            }
        }
        return s;
    }, py::arg("run"), py::arg("matches"), py::arg("train"), py::arg("held"), py::arg("fold"), py::arg("n_folds"), py::arg("masses"), py::arg("tol"), py::arg("n_threads") = 0, py::arg("open_sites") = false, py::arg("use_attention") = false);

    py::class_<SearchSettings>(m, "SearchSettings")
        .def(py::init(&search_settings),
             py::arg("pre_tol_ppm"), py::arg("pre_shift_ppm"), py::arg("frag_tol_ppm"), py::arg("frag_tol_da"), py::arg("frag_shift_ppm"), py::arg("frag_shift_da"),
             py::arg("min_iso_err"), py::arg("max_iso_err"), py::arg("min_charge"), py::arg("max_charge"), py::arg("include_phospho_nl"),
             py::arg("pre_sigma_ppm") = 0.0, py::arg("frag_sigma_ppm") = 0.0, py::arg("frag_sigma_da") = 0.0,
             py::arg("iso_log_prior") = std::array<double, 4>{0.0, 0.0, 0.0, 0.0});

    m.def("search_dda", [](
        const SpectraRun& run, const DigestDB& db,
        double pre_tol_ppm, double pre_shift_ppm,
        double frag_tol_ppm, double frag_tol_da,
        double frag_shift_ppm, double frag_shift_da,
        int min_iso_err, int max_iso_err,
        int min_charge, int max_charge,
        int top_k_per_spec, bool static_carbam_c, bool include_phospho_nl, int n_threads,
        double pre_sigma_ppm, double frag_sigma_ppm, double frag_sigma_da,
        std::array<double, 4> iso_log_prior, int max_spectra, bool compute_ms1
    ) {
        (void)static_carbam_c;      // part of the database
        const SearchSettings set = search_settings(pre_tol_ppm, pre_shift_ppm, frag_tol_ppm, frag_tol_da, frag_shift_ppm, frag_shift_da, min_iso_err, max_iso_err,
                                                   min_charge, max_charge, include_phospho_nl, pre_sigma_ppm, frag_sigma_ppm, frag_sigma_da, iso_log_prior);
        std::vector<PsmHit> hits;
        {
            py::gil_scoped_release rel;
            hits = search_dda(run, db, set, top_k_per_spec, max_spectra, compute_ms1, n_threads);
        }
        return hits_to_dict(hits);
    },
    py::arg("run"), py::arg("db"),
    py::arg("pre_tol_ppm"), py::arg("pre_shift_ppm"),
    py::arg("frag_tol_ppm"), py::arg("frag_tol_da"),
    py::arg("frag_shift_ppm"), py::arg("frag_shift_da"),
    py::arg("min_iso_err"), py::arg("max_iso_err"),
    py::arg("min_charge"), py::arg("max_charge"),
    py::arg("top_k_per_spec"), py::arg("static_carbam_c"), py::arg("include_phospho_nl"),
    py::arg("n_threads") = 0,
    py::arg("pre_sigma_ppm") = 0.0, py::arg("frag_sigma_ppm") = 0.0, py::arg("frag_sigma_da") = 0.0,
    py::arg("iso_log_prior") = std::array<double, 4>{0.0, 0.0, 0.0, 0.0},
    py::arg("max_spectra") = 0, py::arg("compute_ms1") = true);

    // The two stages of the search for the further precursors.
    py::class_<RoughScores>(m, "RoughScores")
        .def("__len__", &RoughScores::size)
        .def("drop_below_typical_decoy", [](RoughScores& r, const DigestDB& db) {
            const int64_t n_pf = static_cast<int64_t>(db.forms.size());
            for (int64_t qi = 0; qi < r.size(); ++qi) {
                for (const auto* c = r.begin(qi); c != r.end(qi); ++c) {
                    if (c->peptidoform < 0 || static_cast<int64_t>(c->peptidoform) >= n_pf)
                        throw std::out_of_range("drop_below_typical_decoy: candidate peptidoform out of range");
                }
            }
            r.drop_below_typical_decoy(db);
        }, py::arg("db"))
        .def("candidates", [](const RoughScores& r, int64_t q) {
            if (q < 0 || q >= r.size()) throw py::index_error("RoughScores: no such query");
            py::list out;
            for (const auto* c = r.begin(q); c != r.end(q); ++c) out.append(py::make_tuple(c->score, c->peptidoform, static_cast<int>(c->charge), static_cast<int>(c->isotope)));
            return out;
        }, py::arg("query"));

    m.def("rough_search", [](const SpectraRun& run, const DigestDB& db, const SearchSettings& settings, const Unmixed& further, int n_threads) {
        if (further.claimed.size() != run.mz.size()) throw std::invalid_argument("rough_search: unmixed claims do not match run peak count");
        for (const auto& q : further.queries) if (q.spec_idx < 0 || q.spec_idx >= run.n_spectra) throw std::out_of_range("rough_search: query spectrum index outside the run");
        py::gil_scoped_release rel;
        return rough_search(run, db, further.queries.data(), static_cast<int64_t>(further.queries.size()), further.claimed.data(), settings, n_threads);
    }, py::arg("run"), py::arg("db"), py::arg("settings"), py::arg("further"), py::arg("n_threads") = 0);

    m.def("full_search", [](const SpectraRun& run, const DigestDB& db, const SearchSettings& settings, const Unmixed& further, const RoughScores& rough,
                            int64_t first, int64_t last, int top_k, int n_threads) {
        const int64_t n = static_cast<int64_t>(further.queries.size());
        if (further.claimed.size() != run.mz.size()) throw std::invalid_argument("full_search: unmixed claims do not match run peak count");
        if (rough.size() != n || first < 0 || last < first || last > n) throw std::out_of_range("full_search: query range outside the list");
        for (int64_t qi = first; qi < last; ++qi) {
            if (further.queries[static_cast<size_t>(qi)].spec_idx < 0 || further.queries[static_cast<size_t>(qi)].spec_idx >= run.n_spectra) throw std::out_of_range("full_search: query spectrum index outside the run");
            for (const auto* c = rough.begin(qi); c != rough.end(qi); ++c) if (c->peptidoform < 0 || c->peptidoform >= static_cast<int32_t>(db.forms.size())) throw std::out_of_range("full_search: candidate peptidoform outside database");
        }
        std::vector<PsmHit> hits;
        {
            py::gil_scoped_release rel;
            hits = full_search(run, db, settings, DdaQueries{further.queries.data(), n, further.claimed.data()}, rough, first, last, top_k, false, n_threads);
        }
        return hits_to_dict(hits);
    }, py::arg("run"), py::arg("db"), py::arg("settings"), py::arg("further"), py::arg("rough"), py::arg("first"), py::arg("last"), py::arg("top_k"), py::arg("n_threads") = 0);

    m.def("compute_dda_ms1_xic", [](
        const SpectraRun& run,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> spec_idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> neutral_mass,
        py::array_t<int8_t, py::array::c_style | py::array::forcecast> charge,
        double pre_shift_ppm, double pre_tol_ppm, int n_threads
    ) {
        py::ssize_t n = spec_idx.size();
        if (neutral_mass.size() != n || charge.size() != n) {
            throw std::invalid_argument("compute_dda_ms1_xic array length mismatch");
        }
        py::array_t<double> cos_a(n), ppm_a(n), log_a(n), dt_a(n);
        {
            py::gil_scoped_release rel;
            compute_dda_ms1_xic(
                run, spec_idx.data(), neutral_mass.data(), charge.data(), static_cast<int64_t>(n),
                pre_shift_ppm, pre_tol_ppm,
                cos_a.mutable_data(), ppm_a.mutable_data(), log_a.mutable_data(), dt_a.mutable_data(),
                n_threads
            );
        }
        return py::make_tuple(cos_a, ppm_a, log_a, dt_a);
    }, py::arg("run"), py::arg("spec_idx"), py::arg("neutral_mass"), py::arg("charge"),
       py::arg("pre_shift_ppm"), py::arg("pre_tol_ppm"), py::arg("n_threads") = 0);

    // Known precursors in the survey scans of a run.
    const auto survey_requests = [](const ArrC<double>& mz, const ArrC<int32_t>& charge, const ArrC<float>& voltage, const ArrC<double>& lo, const ArrC<double>& hi, double tol_ppm, double shift_ppm, double sigma) {
        const py::ssize_t n = mz.size();
        if (charge.size() != n || voltage.size() != n || lo.size() != n || hi.size() != n) throw std::invalid_argument("survey scans: arrays of different length");
        if (!(std::isfinite(tol_ppm) && tol_ppm > 0.0) || !std::isfinite(shift_ppm) || !(std::isfinite(sigma) && sigma > 0.0)) throw std::invalid_argument("survey scans: tolerance and width must be positive");
        std::vector<SurveyRequest> ask;
        ask.reserve(static_cast<size_t>(n));
        for (py::ssize_t i = 0; i < n; ++i) {
            if (!(std::isfinite(mz.data()[i]) && mz.data()[i] > MASS_PROTON) || charge.data()[i] < 1) throw std::invalid_argument("survey scans: m/z and charge must be positive");
            ask.push_back({mz.data()[i], charge.data()[i], voltage.data()[i], lo.data()[i], hi.data()[i]});
        }
        return ask;
    };
    m.def("survey_cycle", [](const SpectraRun& run) { return survey_detail::Lanes(run).cycle; }, py::arg("run"));
    m.def("survey_peaks", [survey_requests](const SpectraRun& run, ArrC<double> mz, ArrC<int32_t> charge, ArrC<float> voltage, ArrC<double> lo, ArrC<double> hi, double tol_ppm, double shift_ppm, double sigma, int most, int n_threads) {
        const auto ask = survey_requests(mz, charge, voltage, lo, hi, tol_ppm, shift_ppm, sigma);
        if (most < 1) throw std::invalid_argument("survey scans: at least one peak must be asked for");
        SurveyPeaks r;
        { py::gil_scoped_release rel; r = survey_peaks(run, ask, tol_ppm, shift_ppm, sigma, most, n_threads); }
        py::array_t<float> features({static_cast<py::ssize_t>(r.request.size()), static_cast<py::ssize_t>(SurveyPeaks::kNames.size())});
        std::copy(r.x.begin(), r.x.end(), features.mutable_data());
        py::dict out;
        out["request"] = vec_to_np(r.request); out["peak_rank"] = vec_to_np(r.rank); out["x"] = features; out["minute"] = vec_to_np(r.minute);
        out["first"] = vec_to_np(r.first); out["last"] = vec_to_np(r.last); out["amount"] = vec_to_np(r.amount);
        return out;
    }, py::arg("run"), py::arg("mz"), py::arg("charge"), py::arg("voltage"), py::arg("lo"), py::arg("hi"), py::arg("tol_ppm"), py::arg("shift_ppm"), py::arg("sigma"), py::arg("most"), py::arg("n_threads") = 1);
    m.def("survey_errors", [survey_requests](const SpectraRun& run, ArrC<double> mz, ArrC<int32_t> charge, ArrC<float> voltage, ArrC<double> minute, double window_ppm, double shift_ppm) {
        const auto ask = survey_requests(mz, charge, voltage, minute, minute, window_ppm, shift_ppm, 1.0);
        std::vector<double> r;
        { py::gil_scoped_release rel; r = survey_errors(run, ask, window_ppm, shift_ppm); }
        return vec_to_np(r);
    }, py::arg("run"), py::arg("mz"), py::arg("charge"), py::arg("voltage"), py::arg("minute"), py::arg("window_ppm"), py::arg("shift_ppm") = 0.0);
    m.def("survey_at", [survey_requests](const SpectraRun& run, ArrC<double> mz, ArrC<int32_t> charge, ArrC<float> voltage, ArrC<double> minute, double tol_ppm, double shift_ppm, double sigma, int n_threads) {
        const auto ask = survey_requests(mz, charge, voltage, minute, minute, tol_ppm, shift_ppm, sigma);
        std::vector<double> r;
        { py::gil_scoped_release rel; r = survey_at(run, ask, tol_ppm, shift_ppm, sigma, n_threads); }
        py::array_t<double> out({static_cast<py::ssize_t>(ask.size()), static_cast<py::ssize_t>(4)});
        std::copy(r.begin(), r.end(), out.mutable_data());
        return out;
    }, py::arg("run"), py::arg("mz"), py::arg("charge"), py::arg("voltage"), py::arg("minute"), py::arg("tol_ppm"), py::arg("shift_ppm"), py::arg("sigma"), py::arg("n_threads") = 1);
    m.def("survey_peak_columns", [] { return std::vector<std::string>(SurveyPeaks::kNames.begin(), SurveyPeaks::kNames.end()); });

    m.def("elution_peaks", [](const SpectraRun& run, ArrC<int32_t> spec_idx, ArrC<double> neutral_mass, ArrC<int8_t> charge, double pre_shift_ppm, double pre_tol_ppm, int n_threads) {
        // Retention time (minutes) of every spectrum and the [first, last] survey retention times of its traced MS1 elution peak (-1 when untraced).
        const py::ssize_t n = spec_idx.size();
        if (neutral_mass.size() != n || charge.size() != n) throw std::invalid_argument("elution_peaks: column lengths differ");
        std::vector<int32_t> survey(static_cast<size_t>(n), -1);
        std::vector<std::array<int32_t, 2>> span(static_cast<size_t>(n), {-1, -1});
        std::vector<float> ms1_rts;
        {
            py::gil_scoped_release rel;
            const SurveyScans surveys(run);
            for (const auto& lane : surveys.lanes) {
                ms1_rts.insert(ms1_rts.end(), lane.minute.begin(), lane.minute.end());
            }
            std::vector<double> scratch(4 * static_cast<size_t>(n));
            double* const s = scratch.data();
            compute_dda_ms1_xic(run, spec_idx.data(), neutral_mass.data(), charge.data(), static_cast<int64_t>(n), pre_shift_ppm, pre_tol_ppm, s, s + n, s + 2 * n, s + 3 * n,
                                n_threads, survey.data(), span.data());
        }
        py::array_t<double> at_rt(n), first_rt(n), last_rt(n);
        const int32_t n_ms1 = static_cast<int32_t>(ms1_rts.size());
        const int32_t* s_ptr = spec_idx.data();
        for (py::ssize_t i = 0; i < n; ++i) {
            const int32_t a = span[static_cast<size_t>(i)][0], b = span[static_cast<size_t>(i)][1];
            const int32_t si = s_ptr[i];
            if (a >= 0 && b >= a && b < n_ms1 && si >= 0 && static_cast<int64_t>(si) < run.n_spectra) {
                at_rt.mutable_at(i) = static_cast<double>(run.rt_min[static_cast<size_t>(si)]);
                first_rt.mutable_at(i) = static_cast<double>(ms1_rts[static_cast<size_t>(a)]);
                last_rt.mutable_at(i) = static_cast<double>(ms1_rts[static_cast<size_t>(b)]);
            } else {
                at_rt.mutable_at(i) = -1.0;
                first_rt.mutable_at(i) = -1.0;
                last_rt.mutable_at(i) = -1.0;
            }
        }
        return py::make_tuple(at_rt, first_rt, last_rt);
    }, py::arg("run"), py::arg("spec_idx"), py::arg("neutral_mass"), py::arg("charge"), py::arg("pre_shift_ppm"), py::arg("pre_tol_ppm"), py::arg("n_threads") = 0);

    m.def("score_dia_window", [](
        const SpectraRun& run,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> win_scans,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> ms1_scans,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_global_idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> prec_mz,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_charge,
        py::array_t<float, py::array::c_style | py::array::forcecast> rt_lo,
        py::array_t<float, py::array::c_style | py::array::forcecast> rt_hi,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> frag_offsets,
        py::array_t<double, py::array::c_style | py::array::forcecast> frag_mz,
        py::array_t<float, py::array::c_style | py::array::forcecast> frag_int,
        double ms2_tol_ppm, double ms2_shift_ppm,
        double ms1_tol_ppm, double ms1_shift_ppm,
        double sigma_scans, int top_p, int n_threads
    ) {
        std::vector<DiaPeakHit> hits;
        {
            py::gil_scoped_release rel;
            hits = score_dia_window(
                run,
                win_scans.data(), static_cast<int64_t>(win_scans.size()),
                ms1_scans.data(), static_cast<int64_t>(ms1_scans.size()),
                static_cast<int64_t>(prec_mz.size()),
                prec_global_idx.data(), prec_mz.data(), prec_charge.data(),
                rt_lo.data(), rt_hi.data(),
                frag_offsets.data(), frag_mz.data(), frag_int.data(),
                ms2_tol_ppm, ms2_shift_ppm, ms1_tol_ppm, ms1_shift_ppm,
                sigma_scans, top_p, n_threads
            );
        }
        return dia_hits_to_dict(hits);
    }, py::arg("run"), py::arg("win_scans"), py::arg("ms1_scans"),
       py::arg("prec_global_idx"), py::arg("prec_mz"), py::arg("prec_charge"),
       py::arg("rt_lo"), py::arg("rt_hi"),
       py::arg("frag_offsets"), py::arg("frag_mz"), py::arg("frag_int"),
       py::arg("ms2_tol_ppm"), py::arg("ms2_shift_ppm"),
       py::arg("ms1_tol_ppm"), py::arg("ms1_shift_ppm"),
       py::arg("sigma_scans"), py::arg("top_p"), py::arg("n_threads") = 0);

    py::class_<MzInvertedIndex>(m, "DiaMs1Index")
        .def_readonly("n_scans", &MzInvertedIndex::n_scans);

    m.def("build_ms1_index", [](
        const SpectraRun& run,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> ms1_scans
    ) {
        py::gil_scoped_release rel;
        return build_ms1_inverted_index(run, ms1_scans.data(), static_cast<int64_t>(ms1_scans.size()));
    });

    m.def("dia_packed_feature_names", []() {
        py::list out;
        for (py::ssize_t i = 0; i < kDiaPackedNFeat; ++i) out.append(std::string(kDiaPackedFeatNames[i]));
        return out;
    });

    // Which rows are right, learned from which are targets (target_law.hpp).
    py::class_<TargetJudge>(m, "TargetJudge")
        .def(py::init([](const ArrC<float>& x, const ArrC<double>& first, const ArrC<int32_t>& rows, const ArrC<uint8_t>& target, double decoys, int n_threads) {
            if (x.ndim() != 2 || first.ndim() != 1 || target.ndim() != 1 || rows.ndim() != 1 || first.size() != x.shape(0) || target.size() != x.shape(0) || !(decoys > 0.0)) throw std::invalid_argument("TargetJudge: one first score and one label for every row");
            for (py::ssize_t k = 0; k < rows.size(); ++k) if (rows.data()[k] < 0 || rows.data()[k] >= x.shape(0)) throw std::out_of_range("TargetJudge: row outside the matrix");
            py::gil_scoped_release rel;
            return TargetJudge(x.data(), static_cast<int64_t>(x.shape(1)), first.data(), rows.data(), target.data(), static_cast<int64_t>(rows.size()), decoys, n_threads);
        }), py::arg("x"), py::arg("first"), py::arg("rows"), py::arg("target"), py::arg("decoys"), py::arg("n_threads") = 1)
        .def("score", [](const TargetJudge& j, const ArrC<float>& x, const ArrC<double>& first, const ArrC<int32_t>& rows, int n_threads) {
            if (x.ndim() != 2 || static_cast<size_t>(x.shape(1)) != j.columns() || first.ndim() != 1 || rows.ndim() != 1 || first.size() != x.shape(0)) throw std::invalid_argument("TargetJudge: one first score for every row, and the columns that it knows");
            for (py::ssize_t k = 0; k < rows.size(); ++k) if (rows.data()[k] < 0 || rows.data()[k] >= x.shape(0)) throw std::out_of_range("TargetJudge: row outside the matrix");
            ArrC<double> out(rows.size());
            double* const o = out.mutable_data();
            { py::gil_scoped_release rel; j.score(x.data(), first.data(), rows.data(), static_cast<int64_t>(rows.size()), o, n_threads); }
            return out;
        }, py::arg("x"), py::arg("first"), py::arg("rows"), py::arg("n_threads") = 1)
        .def_readonly("gain_of_first", &TargetJudge::gain_of_first)
        .def_readonly("gain", &TargetJudge::gain)
        .def_readonly("precision", &TargetJudge::precision)
        .def_readonly("determined", &TargetJudge::determined)
        .def_readonly("turns", &TargetJudge::turns)
        .def_readonly("converged", &TargetJudge::converged);

    m.def("fit_l2_logistic_irls_indexed", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> y,
        py::array_t<double, py::array::c_style | py::array::forcecast> mu,
        py::array_t<double, py::array::c_style | py::array::forcecast> inv_sd,
        double lam,
        py::array_t<double, py::array::c_style | py::array::forcecast> theta0,
        int max_iter, int n_threads, double neg_weight
    ) {
        int64_t d_b = (X_base.ndim() == 2) ? static_cast<int64_t>(X_base.shape(1)) : 0;
        int64_t d_d = (X_dyn.ndim() == 2) ? static_cast<int64_t>(X_dyn.shape(1)) : 0;
        const float* xd = (d_d > 0) ? X_dyn.data() : nullptr;
        const double* t0 = (theta0.size() == d_b + d_d + 1) ? theta0.data() : nullptr;
        IrlsResult res;
        {
            py::gil_scoped_release rel;
            res = fit_l2_logistic_irls_indexed(
                X_base.data(), d_b, xd, d_d,
                idx.data(), static_cast<int64_t>(idx.size()),
                y.data(), mu.data(), inv_sd.data(), lam, t0, max_iter, n_threads, neg_weight
            );
        }
        return py::make_tuple(vec_to_np(res.theta), res.converged, res.n_iter);
    }, py::arg("X_base"), py::arg("X_dyn"), py::arg("idx"), py::arg("y"),
       py::arg("mu"), py::arg("inv_sd"), py::arg("lam"), py::arg("theta0"),
       py::arg("max_iter"), py::arg("n_threads"), py::arg("neg_weight") = 1.0);

    m.def("score_linear_indexed", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> mu,
        py::array_t<double, py::array::c_style | py::array::forcecast> inv_sd,
        py::array_t<double, py::array::c_style | py::array::forcecast> theta,
        int n_threads
    ) {
        int64_t d_b = (X_base.ndim() == 2) ? static_cast<int64_t>(X_base.shape(1)) : 0;
        int64_t d_d = (X_dyn.ndim() == 2) ? static_cast<int64_t>(X_dyn.shape(1)) : 0;
        const float* xd = (d_d > 0) ? X_dyn.data() : nullptr;
        std::vector<double> out;
        {
            py::gil_scoped_release rel;
            out = score_linear_indexed(
                X_base.data(), d_b, xd, d_d,
                idx.data(), static_cast<int64_t>(idx.size()),
                mu.data(), inv_sd.data(), theta.data(), n_threads
            );
        }
        return vec_to_np(out);
    });



    m.def("compute_pair_rt_features", [](
        const std::vector<std::string>& seqs,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> charge,
        py::array_t<double, py::array::c_style | py::array::forcecast> irt
    ) {
        const auto n = static_cast<py::ssize_t>(seqs.size());
        if (charge.size() != n || irt.size() != n) throw std::invalid_argument("retention feature lengths disagree");
        py::array_t<double> arr({n, py::ssize_t(kRtColumns)});
        double* dst = arr.mutable_data();
        py::gil_scoped_release release;
        for (size_t i = 0; i < seqs.size(); ++i)
            write_rt_features(seqs[i], charge.data()[i], irt.data()[i], dst + i * kRtColumns);
        return arr;
    });

    py::class_<DiaRtRows>(m, "DiaRtRows")
        .def(py::init([](const std::vector<std::string>& seqs,
                         py::array_t<int32_t, py::array::c_style | py::array::forcecast> charge,
                         py::array_t<double, py::array::c_style | py::array::forcecast> irt) {
            const auto n = static_cast<py::ssize_t>(seqs.size());
            if (charge.size() != n || irt.size() != n) throw std::invalid_argument("retention feature lengths disagree");
            py::gil_scoped_release release;
            return DiaRtRows(seqs, charge.data(), irt.data());
        }))
        .def("__getitem__", [](const DiaRtRows& rows,
                               py::array_t<int64_t, py::array::c_style | py::array::forcecast> ix) {
            if (ix.ndim() != 1) throw std::invalid_argument("need a vector of retention row ids");
            const int64_t* id = ix.data();
            const auto n = ix.size();
            py::array_t<double> arr({n, py::ssize_t(kRtColumns)});
            double* dst = arr.mutable_data();
            py::gil_scoped_release release;
            rows.check(id, static_cast<size_t>(n));
            for (py::ssize_t i = 0; i < n; ++i) rows.row(static_cast<size_t>(id[i]), dst + i * kRtColumns);
            return arr;
        });

    m.def("build_xic_filtered_dia_ptm_run", [](
        const SpectraRun& run,
        const std::vector<int32_t>& req_spec_idx,
        const std::vector<std::string>& req_seqs,
        const std::vector<int32_t>& req_charges,
        const std::vector<int32_t>& req_k_phospho,
        const std::vector<std::vector<int32_t>>& req_fpos,
        const std::vector<std::vector<double>>& req_fmass,
        const std::vector<int32_t>& req_win_idx,
        const std::vector<std::vector<int32_t>>& win_scans_list,
        double tol_ppm, double shift_ppm, int half_w_scans,
        bool include_pala, bool static_carbam_c, int n_threads
    ) {
        py::gil_scoped_release rel;
        return build_xic_filtered_dia_ptm_run(
            run, req_spec_idx, req_seqs, req_charges, req_k_phospho,
            req_fpos, req_fmass, req_win_idx, win_scans_list, tol_ppm, shift_ppm,
            half_w_scans, include_pala, static_carbam_c, n_threads
        );
    });

    m.def("expand_library_with_decoys", [](
        const std::vector<std::string>& tgt_seq,
        py::array_t<double, py::array::c_style | py::array::forcecast> tgt_pmz,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> tgt_charge,
        py::array_t<double, py::array::c_style | py::array::forcecast> tgt_irt,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> tgt_foff,
        py::array_t<double, py::array::c_style | py::array::forcecast> tgt_fmz,
        py::array_t<float, py::array::c_style | py::array::forcecast> tgt_fint,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> tgt_ftype,
        py::array_t<int16_t, py::array::c_style | py::array::forcecast> tgt_fnum,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> tgt_fz,
        int n_decoys_per_target, int n_threads, uint64_t decoy_seed
    ) {
        const size_t n = tgt_seq.size();
        if (static_cast<size_t>(tgt_pmz.size()) < n || static_cast<size_t>(tgt_charge.size()) < n ||
            static_cast<size_t>(tgt_irt.size()) < n || static_cast<size_t>(tgt_foff.size()) <= n)
            throw std::invalid_argument("Spectral target arrays are too short");
        const auto* off = tgt_foff.data();
        if (off[0] < 0 || !std::is_sorted(off, off + n + 1) ||
            off[n] > tgt_fmz.size() || off[n] > tgt_fint.size() || off[n] > tgt_ftype.size() ||
            off[n] > tgt_fnum.size() || off[n] > tgt_fz.size())
            throw std::invalid_argument("Spectral fragments do not match target offsets");
        BuiltDecoyLib res;
        {
            py::gil_scoped_release rel;
            res = expand_library_with_decoys(
                tgt_seq, tgt_pmz.data(), tgt_charge.data(), tgt_irt.data(),
                tgt_foff.data(), tgt_fmz.data(), tgt_fint.data(),
                tgt_ftype.data(), tgt_fnum.data(), tgt_fz.data(),
                n_decoys_per_target, n_threads, decoy_seed
            );
        }
        py::dict d;
        d["prec_mz"] = vec_to_np(res.prec_mz);
        d["charge"] = vec_to_np(res.charge);
        d["irt"] = vec_to_np(res.irt);
        d["pair_id"] = vec_to_np(res.pair_id);
        d["decoy_rank"] = vec_to_np(res.decoy_rank);
        d["orig_tgt_idx"] = vec_to_np(res.orig_tgt_idx);
        d["pep_seq"] = res.pep_seq;
        d["frag_offsets"] = vec_to_np(res.frag_offsets);
        d["frag_mz"] = vec_to_np(res.frag_mz);
        d["frag_int"] = vec_to_np(res.frag_int);
        return d;
    }, py::arg("tgt_seq"), py::arg("tgt_pmz"), py::arg("tgt_charge"), py::arg("tgt_irt"), py::arg("tgt_foff"), py::arg("tgt_fmz"), py::arg("tgt_fint"), py::arg("tgt_ftype"), py::arg("tgt_fnum"), py::arg("tgt_fz"), py::arg("n_decoys_per_target"), py::arg("n_threads") = 0, py::arg("decoy_seed") = uint64_t{0});


    m.def("compete_dia_fragments", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> scores,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_idx,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> pair_id,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> decoy_rank,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> run_idx,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> strip_idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> rt_apex,
        py::array frag_areas,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> foff_lib,
        py::array_t<double, py::array::c_style | py::array::forcecast> fmz_lib,
        py::array_t<double, py::array::c_style | py::array::forcecast> run_ms2_tol_ppm,
        py::array_t<double, py::array::c_style | py::array::forcecast> run_rt_tol_min,
        double sc_cut, double floor_sc, double max_sc, int min_unclaimed, int n_threads,
        double null_med, py::object fint_lib_obj,
        std::optional<std::vector<std::string>> mod_seqs_opt, py::object lib_charge_obj, bool default_carbam_c,
        std::optional<ArrC<float>> mobility, std::optional<ArrC<double>> run_mobility_tol
    ) {
        if (mobility.has_value() != run_mobility_tol.has_value() || (mobility && (mobility->size() != scores.size() || run_mobility_tol->size() != run_ms2_tol_ppm.size())))
            throw std::invalid_argument("compete_dia_fragments: one mobility per row and one tolerance per run");
        const float* mob = mobility ? mobility->data() : nullptr;
        const double* mob_tol = run_mobility_tol ? run_mobility_tol->data() : nullptr;
        if (frag_areas.ndim() != 2) throw std::runtime_error("frag_areas must be 2D");
        int64_t n = scores.size();
        if (prec_idx.size() != n || pair_id.size() != n || decoy_rank.size() != n
            || run_idx.size() != n || strip_idx.size() != n || rt_apex.size() != n
            || frag_areas.shape(0) != n) {
            throw std::invalid_argument("compete_dia_fragments: row count mismatch");
        }
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> lchg_arr;
        if (mod_seqs_opt && static_cast<int64_t>(mod_seqs_opt->size()) != static_cast<int64_t>(foff_lib.size()) - 1) {
            throw std::invalid_argument("compete_dia_fragments: mod_seqs length must match library size");
        }
        const int32_t* lchg_ptr = nullptr;
        if (!lib_charge_obj.is_none()) {
            lchg_arr = py::cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>(lib_charge_obj);
            if (lchg_arr.size() < foff_lib.size() - 1) throw std::invalid_argument("compete_dia_fragments: lib_charge length mismatch");
            lchg_ptr = lchg_arr.data();
        }
        py::array_t<double, py::array::c_style | py::array::forcecast> fint_arr;
        py::array_t<float, py::array::c_style> fint32;
        const float* fint32_ptr = nullptr;
        const double* fint_ptr = nullptr;
        if (py::isinstance<py::array_t<float>>(fint_lib_obj)) {
            fint32 = py::array_t<float, py::array::c_style>::ensure(fint_lib_obj);
            if (!fint32 || fint32.size() != fmz_lib.size())
                throw std::invalid_argument("compete_dia_fragments: fint_lib length must match fmz_lib");
            fint32_ptr = fint32.data();
        } else if (!fint_lib_obj.is_none()) {
            fint_arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(fint_lib_obj);
            if (!fint_arr || fint_arr.size() != fmz_lib.size()) {
                throw std::invalid_argument("compete_dia_fragments: fint_lib length must match fmz_lib");
            }
            fint_ptr = fint_arr.data();
        }
        int n_cols = static_cast<int>(frag_areas.shape(1));
        int n_runs = static_cast<int>(run_ms2_tol_ppm.size());
        if (run_rt_tol_min.size() != n_runs) {
            throw std::invalid_argument("compete_dia_fragments: run_rt_tol_min length must match run_ms2_tol_ppm");
        }
        if (foff_lib.size() < 1) {
            throw std::invalid_argument("compete_dia_fragments: foff_lib must contain at least 1 offset");
        }
        if (n > 0 && n_runs <= 0) {
            throw std::invalid_argument("compete_dia_fragments: n_runs must be positive when n > 0");
        }
        const int64_t n_lib_prec = static_cast<int64_t>(foff_lib.size()) - 1;
        const int64_t n_fmz = static_cast<int64_t>(fmz_lib.size());
        const int32_t* p_pi_chk = prec_idx.data();
        const int32_t* p_ri_chk = run_idx.data();
        const int64_t* p_fo_chk = foff_lib.data();
        for (int64_t i = 0; i < n; ++i) {
            const int32_t pi = p_pi_chk[i];
            if (pi < 0 || static_cast<int64_t>(pi) >= n_lib_prec) {
                throw std::out_of_range("compete_dia_fragments: prec_idx out of range of foff_lib");
            }
            if (p_fo_chk[pi] < 0 || p_fo_chk[pi + 1] < p_fo_chk[pi] || p_fo_chk[pi + 1] > n_fmz) {
                throw std::out_of_range("compete_dia_fragments: foff_lib slice out of range of fmz_lib");
            }
            const int32_t ri = p_ri_chk[i];
            if (ri < 0 || ri >= n_runs) {
                throw std::out_of_range("compete_dia_fragments: run_idx out of range");
            }
        }
        std::vector<double> out;
        if (frag_areas.dtype().is(py::dtype::of<float>())) {
            auto fa32 = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(frag_areas);
            py::gil_scoped_release rel;
            out = compete_dia_fragments_cpp<float>(
                scores.data(), prec_idx.data(), pair_id.data(), decoy_rank.data(),
                run_idx.data(), strip_idx.data(), rt_apex.data(), fa32.data(),
                n, n_cols, foff_lib.data(), fmz_lib.data(),
                run_ms2_tol_ppm.data(), run_rt_tol_min.data(), n_runs,
                sc_cut, floor_sc, max_sc, min_unclaimed, n_threads, null_med, fint_ptr, mod_seqs_opt ? &(*mod_seqs_opt) : nullptr, lchg_ptr, default_carbam_c, fint32_ptr, mob, mob_tol
            );
        } else {
            auto fa64 = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(frag_areas);
            py::gil_scoped_release rel;
            out = compete_dia_fragments_cpp<double>(
                scores.data(), prec_idx.data(), pair_id.data(), decoy_rank.data(),
                run_idx.data(), strip_idx.data(), rt_apex.data(), fa64.data(),
                n, n_cols, foff_lib.data(), fmz_lib.data(),
                run_ms2_tol_ppm.data(), run_rt_tol_min.data(), n_runs,
                sc_cut, floor_sc, max_sc, min_unclaimed, n_threads, null_med, fint_ptr, mod_seqs_opt ? &(*mod_seqs_opt) : nullptr, lchg_ptr, default_carbam_c, fint32_ptr, mob, mob_tol
            );
        }
        return vec_to_np(out);
    }, py::arg("scores"), py::arg("prec_idx"), py::arg("pair_id"), py::arg("decoy_rank"),
       py::arg("run_idx"), py::arg("strip_idx"), py::arg("rt_apex"), py::arg("frag_areas"),
       py::arg("foff_lib"), py::arg("fmz_lib"), py::arg("run_ms2_tol_ppm"), py::arg("run_rt_tol_min"),
       py::arg("sc_cut"), py::arg("floor_sc"), py::arg("max_sc"), py::arg("min_unclaimed"),
       py::arg("n_threads"), py::arg("null_med") = 0.0, py::arg("fint_lib") = py::none(),
      py::arg("mod_seqs") = py::none(), py::arg("lib_charge") = py::none(), py::arg("default_carbam_c") = false,
      py::arg("mobility") = py::none(), py::arg("run_mobility_tol") = py::none());

    m.def("project_mod_seq_to_decoy", [](const std::string& tgt_mseq, const std::string& dseq, int32_t dr) {
        return project_mod_seq_to_decoy(tgt_mseq, dseq, dr);
    });
    m.def("load_tsv_library_mmap", &load_tsv_library_mmap_cpp,
          py::arg("path"), py::arg("n_decoys_per_target") = 3,
          py::arg("max_frags_per_prec") = 12, py::arg("n_threads") = 0, py::arg("decoy_seed") = uint64_t{0});

    py::class_<DiaRunIndex>(m, "DiaRunIndex")
        .def("n_strips", [](const DiaRunIndex& r) { return static_cast<int64_t>(r.strips.size()); })
        .def("n_ms1", [](const DiaRunIndex& r) { return r.ms1_idx.n_scans; });

    m.def("build_dia_run_index", [](
        const SpectraRun& run,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> ms1_scans,
        const py::list& strip_scans_list,
        const py::list& strip_parity_list,
        int n_threads
    ) {
        const size_t ns = strip_scans_list.size();
        std::vector<py::array_t<int32_t, py::array::c_style | py::array::forcecast>> sc_hold;
        std::vector<py::array_t<int8_t, py::array::c_style | py::array::forcecast>> pa_hold;
        std::vector<const int32_t*> sc_ptrs(ns);
        std::vector<int64_t> sc_lens(ns);
        std::vector<const int8_t*> pa_ptrs(ns, nullptr);
        sc_hold.reserve(ns); pa_hold.reserve(ns);
        for (size_t i = 0; i < ns; ++i) {
            sc_hold.push_back(strip_scans_list[i].cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>());
            sc_ptrs[i] = sc_hold.back().data();
            sc_lens[i] = static_cast<int64_t>(sc_hold.back().size());
            if (i < strip_parity_list.size() && !strip_parity_list[i].is_none()) {
                pa_hold.push_back(strip_parity_list[i].cast<py::array_t<int8_t, py::array::c_style | py::array::forcecast>>());
                if (pa_hold.back().size() == sc_hold.back().size()) pa_ptrs[i] = pa_hold.back().data();
            }
        }
        DiaRunIndex index;
        {
            py::gil_scoped_release rel;
            index = build_dia_run_index(run, ms1_scans.data(), static_cast<int64_t>(ms1_scans.size()), sc_ptrs, sc_lens, pa_ptrs, n_threads);
        }
        const bool looks_into_run = index.run != nullptr;
        py::object out = py::cast(std::move(index));
        if (looks_into_run) py::detail::keep_alive_impl(out, py::cast(&run, py::return_value_policy::reference));      // others own their spectra, and the run can go
        return out;
    }, py::arg("run"), py::arg("ms1_scans"), py::arg("strip_scans_list"),
       py::arg("strip_parity_list"), py::arg("n_threads") = 0);

    py::class_<Evidence>(m, "Evidence")
        .def_readonly("start", &Evidence::start)
        .def_readonly("penalty", &Evidence::penalty)
        .def_property_readonly("columns", [](const Evidence& e) { return vec_to_np(e.column); })
        .def_property_readonly("values", [](const Evidence& e) { return vec_to_np(e.value); })
        .def_property_readonly("edges", [](const Evidence& e) { return vec_to_np(e.edge); })
        .def_property_readonly("weights", [](const Evidence& e) { return vec_to_np(e.weight); })
        .def_property_readonly("fitted", [](const Evidence& e) { return vec_to_np(e.fitted); })
        .def_property_readonly("lot", [](const Evidence& e) { return vec_to_np(e.lot); })
        .def("part", [](const Evidence& e, py::array_t<int32_t, py::array::c_style | py::array::forcecast> columns) { return part_of(e, columns.data(), columns.size()); }, py::arg("columns"))
        .def("score", [](const Evidence& e, py::array_t<float, py::array::c_style | py::array::forcecast> base, py::array_t<float, py::array::c_style | py::array::forcecast> more, py::array_t<int32_t, py::array::c_style | py::array::forcecast> index, int n_threads) {
            const auto mv = validate_hgb_matrices(base, more, "Evidence.score");
            validate_hgb_row_idx(index, mv.n_rows, false, "index", "Evidence.score");
            for (const int32_t c : e.column) if (c < 0 || c >= mv.d_b + mv.d_d) throw std::invalid_argument("Evidence.score: invalid column index");
            std::vector<double> out;
            { py::gil_scoped_release rel; out = score_evidence(e, mv.xb, mv.d_b, mv.xd, mv.d_d, index.data(), static_cast<int64_t>(index.size()), n_threads); }
            return vec_to_np(out);
        }, py::arg("base"), py::arg("more"), py::arg("index"), py::arg("n_threads"));

    py::class_<Promise>(m, "Promise")
        .def(py::init([](const std::vector<std::vector<const Evidence*>>& looks, const std::vector<double>& start, const std::vector<std::vector<double>>& least, py::array_t<uint8_t, py::array::c_style | py::array::forcecast> judge_of) {
            if (judge_of.ndim() != 1) throw std::invalid_argument("Promise: judge_of must be 1D");
            if (looks.empty() || start.size() != looks.size() || least.size() != looks.size()) throw std::invalid_argument("Promise: the looks of a judge, its start and its bars go together");
            Promise p;
            for (size_t f = 0; f < looks.size(); ++f) {
                if (looks[f].size() != Promise::kLooks || least[f].size() != Promise::kLooks) throw std::invalid_argument("Promise: a judge looks three times");
                Promise::Judge judge;
                judge.start = start[f];
                for (size_t k = 0; k < Promise::kLooks; ++k) {
                    if (looks[f][k] == nullptr) throw std::invalid_argument("Promise: a look is missing");
                    for (const int32_t c : looks[f][k]->column) if (c < 0 || c >= kDiaPackedNFeatCore) throw std::invalid_argument("Promise: a judge knows columns that a candidate does not have");
                    judge.look[k] = *looks[f][k];
                    judge.least[k] = least[f][k];
                }
                p.judge.push_back(std::move(judge));
            }
            p.judge_of.assign(judge_of.data(), judge_of.data() + judge_of.size());
            for (const uint8_t f : p.judge_of) if (f >= p.judge.size()) throw std::invalid_argument("Promise: no such judge");
            return p;
        }), py::arg("looks"), py::arg("start"), py::arg("least"), py::arg("judge_of"))
        .def_property_readonly("looks", [](const Promise& p) {
            std::vector<std::vector<Evidence>> out;
            for (const auto& j : p.judge) out.emplace_back(j.look.begin(), j.look.end());
            return out;
        })
        .def_property_readonly("start", [](const Promise& p) {
            std::vector<double> out;
            for (const auto& j : p.judge) out.push_back(j.start);
            return out;
        })
        .def_property_readonly("least", [](const Promise& p) {
            std::vector<std::vector<double>> out;
            for (const auto& j : p.judge) out.emplace_back(j.least.begin(), j.least.end());
            return out;
        });

    m.def("score_dia_all_strips_packed", [](
        const DiaRunIndex& ridx,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> strip_prec_off,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> strip_prec_ids,
        py::array_t<double, py::array::c_style | py::array::forcecast> lib_prec_mz,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> lib_prec_charge,
        py::array_t<float, py::array::c_style | py::array::forcecast> lib_rt_lo,
        py::array_t<float, py::array::c_style | py::array::forcecast> lib_rt_hi,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> lib_frag_off,
        py::array_t<double, py::array::c_style | py::array::forcecast> lib_frag_mz,
        py::array_t<float, py::array::c_style | py::array::forcecast> lib_frag_int,
        double ms2_tol_ppm, double ms2_shift_ppm,
        double ms1_tol_ppm, double ms1_shift_ppm,
        double sigma_scans, int top_p, int n_threads, double raw_pick_mix,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> lib_pair_id,
        py::bytes seq_buf,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> seq_off,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> lib_use_xby,
        bool run_nnls,
        py::array_t<float, py::array::c_style | py::array::forcecast> lib_pred_rt,
        double rt_sigma, int min_frag_hits, double ms1_sig_ppm, double ms2_sig_ppm,
        std::optional<py::array_t<float, py::array::c_style | py::array::forcecast>> mobility_lo, std::optional<py::array_t<float, py::array::c_style | py::array::forcecast>> mobility_hi, double mobility_sigma, double mobility_slice,
        const Promise* promise
    ) {
        const int64_t n_lib = static_cast<int64_t>(lib_prec_mz.size());
        if (promise != nullptr && static_cast<int64_t>(promise->judge_of.size()) != n_lib) throw std::invalid_argument("promise: one judge per library entry");
        if (mobility_lo.has_value() != mobility_hi.has_value() || (mobility_lo && (mobility_lo->size() != n_lib || mobility_hi->size() != n_lib)))
            throw std::invalid_argument("mobility windows: one lower and one upper end per library entry");
        const float* mob0 = mobility_lo ? mobility_lo->data() : nullptr;
        const float* mob1 = mobility_hi ? mobility_hi->data() : nullptr;
        const int32_t* ppid = (lib_pair_id.size() == n_lib) ? lib_pair_id.data() : nullptr;
        const float* pprt = (lib_pred_rt.size() == n_lib) ? lib_pred_rt.data() : nullptr;
        char* sbuf_raw = nullptr; py::ssize_t sbuf_len = 0;
        PYBIND11_BYTES_AS_STRING_AND_SIZE(seq_buf.ptr(), &sbuf_raw, &sbuf_len);
        const char* sbuf = (seq_off.size() > 1 && sbuf_len > 0) ? sbuf_raw : nullptr;
        const int32_t* soff = (sbuf != nullptr) ? seq_off.data() : nullptr;
        const uint8_t* ux = (lib_use_xby.size() == n_lib && sbuf != nullptr) ? lib_use_xby.data() : nullptr;
        std::vector<PackedDiaHits> chunks;
        {
            py::gil_scoped_release rel;
            std::optional<PromiseGate> gate;
            if (promise != nullptr) gate.emplace(*promise, ms2_tol_ppm, ms1_sig_ppm);
            chunks = score_dia_all_strips_packed(
                ridx, strip_prec_off.data(), strip_prec_ids.data(),
                lib_prec_mz.data(), lib_prec_charge.data(),
                lib_rt_lo.data(), lib_rt_hi.data(),
                lib_frag_off.data(), lib_frag_mz.data(), lib_frag_int.data(),
                ms2_tol_ppm, ms2_shift_ppm, ms1_tol_ppm, ms1_shift_ppm,
                sigma_scans, top_p, n_threads, raw_pick_mix,
                ppid, sbuf, soff, ux, run_nnls, pprt, rt_sigma,
                min_frag_hits, ms1_sig_ppm, ms2_sig_ppm, mob0, mob1, mobility_sigma, mobility_slice, gate ? &*gate : nullptr
            );
        }
        return packed_chunks_to_dict(chunks, n_threads);
    }, py::arg("ridx"), py::arg("strip_prec_off"), py::arg("strip_prec_ids"),
       py::arg("lib_prec_mz"), py::arg("lib_prec_charge"), py::arg("lib_rt_lo"), py::arg("lib_rt_hi"),
       py::arg("lib_frag_off"), py::arg("lib_frag_mz"), py::arg("lib_frag_int"),
       py::arg("ms2_tol_ppm"), py::arg("ms2_shift_ppm"), py::arg("ms1_tol_ppm"), py::arg("ms1_shift_ppm"),
       py::arg("sigma_scans"), py::arg("top_p"), py::arg("n_threads"), py::arg("raw_pick_mix"),
       py::arg("lib_pair_id"), py::arg("seq_buf"), py::arg("seq_off"), py::arg("lib_use_xby"),
       py::arg("run_nnls"), py::arg("lib_pred_rt"), py::arg("rt_sigma"), py::arg("min_frag_hits"),
       py::arg("ms1_sig_ppm"), py::arg("ms2_sig_ppm"), py::arg("mobility_lo") = py::none(), py::arg("mobility_hi") = py::none(), py::arg("mobility_sigma") = 0.0, py::arg("mobility_slice") = 0.0, py::arg("promise") = py::none());

    m.def("predict_dia_rt", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> irt,
        py::array_t<double, py::array::c_style | py::array::forcecast> xk,
        py::array_t<double, py::array::c_style | py::array::forcecast> yk,
        py::object feats_obj, py::object mu_obj, py::object inv_sd_obj, py::object beta_obj,
        double bias, double rt_min, double rt_max, int n_threads,
        std::optional<py::array_t<int64_t, py::array::c_style | py::array::forcecast>> indices
    ) {
        if (yk.size() != xk.size() || (indices && indices->size() != irt.size()))
            throw std::invalid_argument("retention time input lengths disagree");
        using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
        Array fa, ma, isa, ba;
        const double* fp = nullptr; const double* mp = nullptr; const double* isp = nullptr; const double* bp = nullptr;
        const DiaRtRows* rows = nullptr;
        const int64_t* ix = indices ? indices->data() : nullptr;
        int64_t df = 0;
        if (!feats_obj.is_none() && !beta_obj.is_none() && !mu_obj.is_none() && !inv_sd_obj.is_none()) {
            ma = mu_obj.cast<Array>();
            isa = inv_sd_obj.cast<Array>();
            ba = beta_obj.cast<Array>();
            if (py::isinstance<DiaRtRows>(feats_obj)) {
                rows = &feats_obj.cast<const DiaRtRows&>();
                rows->check(ix, static_cast<size_t>(irt.size()));
                df = kRtColumns;
            } else {
                fa = feats_obj.cast<Array>();
                if (ix || fa.ndim() != 2 || fa.shape(0) != irt.size())
                    throw std::invalid_argument("retention feature row count mismatch");
                fp = fa.data();
                df = fa.shape(1);
            }
            if (ma.size() != df || isa.size() != df || ba.size() != df)
                throw std::invalid_argument("retention model column count mismatch");
            mp = ma.data(); isp = isa.data(); bp = ba.data();
        }
        std::vector<double> out;
        {
            py::gil_scoped_release rel;
            out = predict_dia_rt_cpp(
                irt.data(), static_cast<int64_t>(irt.size()),
                xk.data(), yk.data(), static_cast<int64_t>(xk.size()),
                fp, df, mp, isp, bp, bias, rt_min, rt_max, n_threads, rows, ix
            );
        }
        return vec_to_np(out);
    }, py::arg("irt"), py::arg("xk"), py::arg("yk"), py::arg("features"), py::arg("mu"),
       py::arg("inv_sd"), py::arg("beta"), py::arg("bias"), py::arg("rt_min"), py::arg("rt_max"),
       py::arg("n_threads"), py::arg("indices") = py::none());

    m.def("fit_hgb_indexed_cpp", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> fit_idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> y_fit,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> col_map,
        int max_iter, double lr, double l2_reg,
        int max_depth, int max_leaf_nodes, int min_samples_leaf,
        uint64_t seed, int n_threads, std::optional<py::array_t<double, py::array::c_style | py::array::forcecast>> start, double columns,
        std::optional<py::array_t<float, py::array::c_style | py::array::forcecast>> weight
    ) {
        const auto mv = validate_hgb_matrices(X_base, X_dyn, "fit_hgb_indexed_cpp");
        if (start) validate_hgb_1d_len(*start, mv.n_rows, "start", "fit_hgb_indexed_cpp");
        if (weight) validate_hgb_1d_len(*weight, static_cast<int64_t>(fit_idx.size()), "weight", "fit_hgb_indexed_cpp");
        validate_hgb_row_idx(fit_idx, mv.n_rows, true, "fit_idx", "fit_hgb_indexed_cpp");
        validate_hgb_1d_len(y_fit, static_cast<int64_t>(fit_idx.size()), "y_fit", "fit_hgb_indexed_cpp");
        if (col_map.ndim() != 1 || col_map.size() > std::numeric_limits<int32_t>::max())
            throw std::invalid_argument("fit_hgb_indexed_cpp: col_map must be 1D");
        HgbModel mdl;
        {
            py::gil_scoped_release rel;
            mdl = fit_hgb_indexed_cpp(
                mv.xb, mv.d_b, mv.xd, mv.d_d,
                fit_idx.data(), y_fit.data(), static_cast<int32_t>(fit_idx.size()),
                col_map.data(), static_cast<int32_t>(col_map.size()),
                max_iter, lr, l2_reg, max_depth, max_leaf_nodes, min_samples_leaf, seed, n_threads,
                start ? start->data() : nullptr, columns, weight ? weight->data() : nullptr
            );
        }
        return py::make_tuple(
            vec_to_np(mdl.tree_off), vec_to_np(mdl.feat_idx), vec_to_np(mdl.thresh),
            vec_to_np(mdl.value), vec_to_np(mdl.left), vec_to_np(mdl.right),
            vec_to_np(mdl.is_leaf), vec_to_np(mdl.miss_left), mdl.baseline
        );
    }, py::arg("X_base"), py::arg("X_dyn"), py::arg("fit_idx"), py::arg("y_fit"), py::arg("col_map"), py::arg("max_iter"), py::arg("lr"), py::arg("l2_reg"), py::arg("max_depth"), py::arg("max_leaf_nodes"), py::arg("min_samples_leaf"), py::arg("seed"), py::arg("n_threads"), py::arg("start") = py::none(), py::arg("columns") = 1.0, py::arg("weight") = py::none());

    m.def("fit_evidence", [](py::array_t<float, py::array::c_style | py::array::forcecast> base, py::array_t<float, py::array::c_style | py::array::forcecast> more, py::array_t<int32_t, py::array::c_style | py::array::forcecast> index,
                             py::array_t<float, py::array::c_style | py::array::forcecast> right, py::array_t<int32_t, py::array::c_style | py::array::forcecast> columns, const Evidence* like, int n_threads) {
        const auto mv = validate_hgb_matrices(base, more, "fit_evidence");
        validate_hgb_row_idx(index, mv.n_rows, true, "index", "fit_evidence");
        validate_hgb_1d_len(right, static_cast<int64_t>(index.size()), "right", "fit_evidence");
        hgb_detail::validate_finite_labels(right.data(), static_cast<int32_t>(right.size()), "fit_evidence");
        if (columns.ndim() != 1) throw std::invalid_argument("fit_evidence: columns must be 1D");
        for (py::ssize_t k = 0; k < columns.size(); ++k) if (columns.data()[k] < 0 || columns.data()[k] >= mv.d_b + mv.d_d) throw std::invalid_argument("fit_evidence: no such column");
        Evidence e;
        { py::gil_scoped_release rel; e = fit_evidence(mv.xb, mv.d_b, mv.xd, mv.d_d, index.data(), right.data(), static_cast<int64_t>(index.size()), columns.data(), static_cast<int32_t>(columns.size()), like, n_threads); }
        return e;
    }, py::arg("base"), py::arg("more"), py::arg("index"), py::arg("right"), py::arg("columns"), py::arg("like").none(true), py::arg("n_threads"));

    m.def("fit_hgb_early_stop_indexed_cpp", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> it_idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> y_it,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> iv_idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> y_iv,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> col_map,
        int step, int cap, double lr, double l2_reg,
        int max_depth, int max_leaf_nodes, int min_samples_leaf,
        uint64_t seed, int n_threads, std::optional<py::array_t<double, py::array::c_style | py::array::forcecast>> start
    ) {
        const auto mv = validate_hgb_matrices(X_base, X_dyn, "fit_hgb_early_stop_indexed_cpp");
        if (start) validate_hgb_1d_len(*start, mv.n_rows, "start", "fit_hgb_early_stop_indexed_cpp");
        validate_hgb_row_idx(it_idx, mv.n_rows, true, "it_idx", "fit_hgb_early_stop_indexed_cpp");
        validate_hgb_1d_len(y_it, static_cast<int64_t>(it_idx.size()), "y_it", "fit_hgb_early_stop_indexed_cpp");
        validate_hgb_row_idx(iv_idx, mv.n_rows, true, "iv_idx", "fit_hgb_early_stop_indexed_cpp");
        validate_hgb_1d_len(y_iv, static_cast<int64_t>(iv_idx.size()), "y_iv", "fit_hgb_early_stop_indexed_cpp");
        if (col_map.ndim() != 1 || col_map.size() > std::numeric_limits<int32_t>::max())
            throw std::invalid_argument("fit_hgb_early_stop_indexed_cpp: col_map must be 1D");
        int32_t best_it = step;
        {
            py::gil_scoped_release rel;
            best_it = fit_hgb_early_stop_indexed_cpp(
                mv.xb, mv.d_b, mv.xd, mv.d_d,
                it_idx.data(), y_it.data(), static_cast<int32_t>(it_idx.size()),
                iv_idx.data(), y_iv.data(), static_cast<int32_t>(iv_idx.size()),
                col_map.data(), static_cast<int32_t>(col_map.size()),
                step, cap, lr, l2_reg, max_depth, max_leaf_nodes, min_samples_leaf, seed, n_threads,
                start ? start->data() : nullptr
            );
        }
        return best_it;
    }, py::arg("X_base"), py::arg("X_dyn"), py::arg("it_idx"), py::arg("y_it"), py::arg("iv_idx"), py::arg("y_iv"), py::arg("col_map"), py::arg("step"), py::arg("cap"), py::arg("lr"), py::arg("l2_reg"), py::arg("max_depth"), py::arg("max_leaf_nodes"), py::arg("min_samples_leaf"), py::arg("seed"), py::arg("n_threads"), py::arg("start") = py::none());

    m.def("score_hgb_trees_indexed", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> idx,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> tree_off,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> feat_idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> thresh,
        py::array_t<double, py::array::c_style | py::array::forcecast> value,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> left,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> right,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> is_leaf,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> miss_left,
        double baseline, int n_threads
    ) {
        const auto mv = validate_hgb_matrices(X_base, X_dyn, "score_hgb_trees_indexed");
        validate_hgb_row_idx(idx, mv.n_rows, false, "idx", "score_hgb_trees_indexed");
        validate_hgb_trees(tree_off, feat_idx, thresh, value, left, right, is_leaf, miss_left, mv.d_b + mv.d_d, "score_hgb_trees_indexed");
        int64_t n_trees = static_cast<int64_t>(tree_off.size()) - 1;
        std::vector<double> out;
        {
            py::gil_scoped_release rel;
            out = score_hgb_trees_indexed(
                mv.xb, mv.d_b, mv.xd, mv.d_d, idx.data(), static_cast<int64_t>(idx.size()),
                tree_off.data(), n_trees, feat_idx.data(), thresh.data(), value.data(),
                left.data(), right.data(), is_leaf.data(), miss_left.data(), baseline, n_threads
            );
        }
        return vec_to_np(out);
    });

    // Sorted peak groups: emit each relative score as soon as the two best values are known.
    m.def("peak_gaps", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> scores,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> keys
    ) {
        const py::ssize_t n = scores.size();
        if (keys.size() != n) throw std::invalid_argument("peak gap: one key per score required");
        const double* sc = scores.data();
        const int64_t* key = keys.data();
        py::array_t<float> result(n);
        float* out = result.mutable_data();
        py::gil_scoped_release release;
        for (py::ssize_t start = 0; start < n;) {
            py::ssize_t best = start, end = start + 1;
            double next = -1e30;
            for (; end < n && key[end] == key[start]; ++end) {
                if (sc[end] > sc[best]) { next = sc[best]; best = end; }
                else if (sc[end] > next) next = sc[end];
            }
            for (py::ssize_t j = start; j < end; ++j) out[j] = static_cast<float>(sc[j] - sc[best]);
            out[best] = end == start + 1 ? 5.0f : static_cast<float>(sc[best] - next);
            start = end;
        }
        return result;
    });

    m.def("best_peak_contiguous", [](
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> indices,
        py::array_t<double, py::array::c_style | py::array::forcecast> scores,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> peak_rank,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> entity_key
    ) {
        std::vector<int32_t> out;
        {
            py::gil_scoped_release rel;
            out = best_peak_contiguous_cpp(
                indices.data(), static_cast<int64_t>(indices.size()),
                scores.data(), peak_rank.data(), entity_key.data()
            );
        }
        return vec_to_np(out);
    });

    m.def("multi_knockoff_paired_dense", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> scores,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> is_target,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> pair_id,
        int64_t n_pairs_u, int m_dec
    ) {
        std::pair<std::vector<double>, std::vector<uint8_t>> res;
        {
            py::gil_scoped_release rel;
            res = multi_knockoff_paired_dense_cpp(
                scores.data(), is_target.data(), pair_id.data(),
                static_cast<int64_t>(scores.size()), n_pairs_u, m_dec
            );
        }
        py::array_t<bool> win(static_cast<py::ssize_t>(res.second.size()));
        if (!res.second.empty()) std::memcpy(win.mutable_data(), res.second.data(), res.second.size());
        return py::make_tuple(vec_to_np(res.first), win);
    });

    m.def("collapse_and_mk_q_dense", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> scores,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> is_target,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> pair_id,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> entity_key,
        int64_t n_entities, int64_t n_pairs_u, int m_dec
    ) {
        std::pair<std::vector<double>, std::vector<uint8_t>> res;
        {
            py::gil_scoped_release rel;
            res = collapse_and_mk_q_dense_cpp(
                scores.data(), is_target.data(), pair_id.data(), entity_key.data(),
                static_cast<int64_t>(scores.size()), n_entities, n_pairs_u, m_dec
            );
        }
        py::array_t<bool> bm(static_cast<py::ssize_t>(res.second.size()));
        if (!res.second.empty()) std::memcpy(bm.mutable_data(), res.second.data(), res.second.size());
        return py::make_tuple(vec_to_np(res.first), bm);
    });

    m.def("fill_dia_dyn_1run", [](
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> rt_apex,
        py::array_t<double, py::array::c_style | py::array::forcecast> fwhm_scans,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> rt_idx_src,
        py::array_t<double, py::array::c_style | py::array::forcecast> pred_by_key,
        double sigma_rt, bool rt_valid, double inv_fwhm_med,
        py::array_t<float, py::array::c_style> X_dyn,
        py::object rt_z_out_obj, int n_threads
    ) {
        int64_t d_dyn = (X_dyn.ndim() == 2) ? static_cast<int64_t>(X_dyn.shape(1)) : 0;
        double* rzp = nullptr;
        py::array_t<double, py::array::c_style> rza;
        if (!rt_z_out_obj.is_none()) {
            rza = rt_z_out_obj.cast<py::array_t<double, py::array::c_style>>();
            rzp = rza.mutable_data();
        }
        float* xdp = X_dyn.mutable_data();
        py::gil_scoped_release rel;
        fill_dia_dyn_1run_cpp(
            idx.data(), static_cast<int64_t>(idx.size()),
            rt_apex.data(), fwhm_scans.data(), rt_idx_src.data(),
            rt_valid ? pred_by_key.data() : nullptr,
            sigma_rt, rt_valid, inv_fwhm_med, xdp, d_dyn, rzp, n_threads
        );
    });


    m.def("build_dia_il_prot_csr", [](
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> uniq_pids,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> t_lib_idx,
        const py::list& pair_seqs,
        const py::list& prot_lib
    ) {
        const int64_t n_up = static_cast<int64_t>(uniq_pids.size());
        const int32_t* up = uniq_pids.data();
        const int32_t* tli = t_lib_idx.data();
        PyObject* ps_ptr = pair_seqs.ptr();
        PyObject* pl_ptr = prot_lib.ptr();
        // Copy only strings referenced by uniq_pids into compact flat vectors
        std::vector<std::string> sub_seq(static_cast<size_t>(n_up));
        std::vector<std::string> sub_prot(static_cast<size_t>(n_up));
        std::vector<int32_t> ident(static_cast<size_t>(n_up));
        for (int64_t ui = 0; ui < n_up; ++ui) {
            int32_t pv = up[ui];
            int32_t ti = tli[pv];
            Py_ssize_t l1 = 0, l2 = 0;
            const char* s1 = PyUnicode_AsUTF8AndSize(PyList_GET_ITEM(ps_ptr, pv), &l1);
            const char* s2 = PyUnicode_AsUTF8AndSize(PyList_GET_ITEM(pl_ptr, ti), &l2);
            sub_seq[static_cast<size_t>(ui)].assign(s1 ? s1 : "", s1 ? static_cast<size_t>(l1) : 0);
            sub_prot[static_cast<size_t>(ui)].assign(s2 ? s2 : "", s2 ? static_cast<size_t>(l2) : 0);
            ident[static_cast<size_t>(ui)] = static_cast<int32_t>(ui);
        }
        DiaIlProtCsr csr;
        {
            py::gil_scoped_release rel;
            csr = build_dia_il_prot_csr_cpp(ident.data(), n_up, ident.data(), sub_seq, sub_prot);
        }
        return py::make_tuple(vec_to_np(csr.uniq_il_for_pid), csr.all_prots, vec_to_np(csr.off_p), vec_to_np(csr.ids_p));
    });

    m.def("transition_maxlfq", [](ArrC<int32_t> run, ArrC<float> area, ArrC<float> survey, ArrC<int64_t> first_row, ArrC<int64_t> first_precursor, int64_t n_runs, int n_threads) {
        const int64_t rows = run.size(), precursors = first_row.size() - 1, groups = first_precursor.size() - 1;
        if (area.ndim() != 2 || area.shape(0) != rows || survey.size() != rows || precursors < 0 || groups < 0 || n_runs < 0) throw std::invalid_argument("transition_maxlfq: one run, one line of areas and one survey area for every row expected");
        const auto rising = [](const int64_t* p, int64_t n, int64_t last) {
            if (p[0] != 0 || p[n] != last) return false;
            for (int64_t i = 0; i < n; ++i) if (p[i + 1] < p[i]) return false;
            return true;
        };
        if (!rising(first_row.data(), precursors, rows) || !rising(first_precursor.data(), groups, precursors)) throw std::out_of_range("transition_maxlfq: rows of precursors or precursors of groups do not fit");
        for (int64_t q = 0; q < rows; ++q) if (run.data()[q] < 0 || run.data()[q] >= n_runs) throw std::out_of_range("transition_maxlfq: no such run");
        std::vector<double> flat;
        const int64_t nf = area.shape(1);
        const int32_t* pr = run.data(); const float* pa = area.data(); const float* ps = survey.data(); const int64_t* fr = first_row.data(); const int64_t* fp = first_precursor.data();
        { py::gil_scoped_release rel; flat = transition_maxlfq(pr, pa, ps, fr, fp, groups, n_runs, nf, n_threads); }
        py::array_t<double> out({static_cast<py::ssize_t>(groups), static_cast<py::ssize_t>(n_runs)});
        std::copy(flat.begin(), flat.end(), out.mutable_data());
        return out;
    }, py::arg("run"), py::arg("area"), py::arg("survey"), py::arg("first_row"), py::arg("first_precursor"), py::arg("n_runs"), py::arg("n_threads") = 0);

    m.def("interference_weighted_precursor_quant_batch", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> F_batch,
        int n_threads
    ) {
        if (F_batch.ndim() != 3) throw std::runtime_error("F_batch must be 3D (n_prec, n_runs, n_frags)");
        int64_t npq = static_cast<int64_t>(F_batch.shape(0));
        int64_t nr = static_cast<int64_t>(F_batch.shape(1));
        int64_t nf = static_cast<int64_t>(F_batch.shape(2));
        std::vector<double> flat;
        {
            py::gil_scoped_release rel;
            flat = interference_weighted_precursor_quant_batch_cpp(F_batch.data(), npq, nr, nf, n_threads);
        }
        py::array_t<double> arr({static_cast<py::ssize_t>(npq), static_cast<py::ssize_t>(nr)});
        if (!flat.empty()) std::memcpy(arr.mutable_data(), flat.data(), flat.size() * sizeof(double));
        return arr;
    }, py::arg("F_batch"), py::arg("n_threads") = 0);

    m.def("nnls", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> A,
        py::array_t<double, py::array::c_style | py::array::forcecast> b
    ) {
        if (A.ndim() != 2 || b.ndim() != 1) throw std::runtime_error("A must be 2D and b 1D");
        int m_rows = static_cast<int>(A.shape(0));
        int n_cols = static_cast<int>(A.shape(1));
        if (b.shape(0) != m_rows) throw std::runtime_error("A/b row count mismatch");
        std::vector<double> x;
        bool conv = false;
        int n_iter = 0;
        nnls_lawson_hanson(A.data(), m_rows, n_cols, b.data(), x, conv, n_iter);
        return py::make_tuple(vec_to_np(x), conv, n_iter);
    });
}

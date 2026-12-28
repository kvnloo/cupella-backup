#pragma once
// Deterministic C++20 1D residual sequence ConvNet with full-fragment mobile-proton prefix/suffix pooling
// for run-specific MS2 fragment-intensity residual learning on top of additive + boosted-tree logits.
//
// Strictly out-of-fold by peptide family (identical fold for target and all paired decoys), 0-initialized
// output head (Epoch 0 == exact tree baseline), trained over one cycle of the step size with the pass that is best on
// held-out peptide families kept, and reduced across 16 fixed deterministic chunks so 1 thread and N threads produce
// bit-identical IEEE-754 weights.
#include "one_cycle.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__)
#define CUPELLA_SPEC_CLONES __attribute__((target_clones("default", "avx2", "avx512f"), noinline))
#else
#define CUPELLA_SPEC_CLONES
#endif

namespace cupella {
namespace spec_net {

constexpr int kDim = 48;
constexpr int kKernel = 5;
constexpr int kHalf = kKernel / 2;
constexpr int kDepth = 4;
constexpr int kDilations[kDepth] = {1, 2, 4, 1};
constexpr int kTokens = 25;         // 0=other, 1..20=ACDEFGHIKLMNPQRSTVWY, 21=M(ox), 22=pS, 23=pT, 24=pY
constexpr int kPos = 10;            // clamped distance 0..9 from N- and C-terminus
constexpr int kCharges = 5;         // precursor charge 1..5+
constexpr int kBondGlobal = 8;      // bond/peptide scalar physics features
constexpr int kBondIn = 4 * kDim + kBondGlobal;   // [h_{b-1}, h_b, mean(h_{0..b-1}), mean(h_{b..L-1}), g_b] = 136
constexpr int kBondHid = 64;
constexpr int kSlots = 8;           // (loss in 0..1) * 4 + (frag_z - 1) * 2 + (type in 0..1: b=0, y=1)
constexpr int kBatch = 64;
constexpr int kChunks = 16;

inline int ion_slot(int type, int frag_charge, int loss) noexcept {
    if (type < 0 || type > 1 || frag_charge < 1 || frag_charge > 2) return -1;
    const int l = loss != 0 ? 1 : 0;
    return l * 4 + (frag_charge - 1) * 2 + type;
}

inline uint64_t mix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct Layout {
    int o_tok = 0;
    int o_pn = o_tok + kTokens * kDim;
    int o_pc = o_pn + kPos * kDim;
    int o_z = o_pc + kPos * kDim;
    int o_cw[kDepth]{};
    int o_cb[kDepth]{};
    int o_wh = 0, o_bh = 0, o_wo = 0, o_bo = 0, total = 0;

    constexpr Layout() noexcept {
        int cur = o_z + kCharges * kDim;
        for (int d = 0; d < kDepth; ++d) {
            o_cw[d] = cur; cur += kKernel * kDim * kDim;
            o_cb[d] = cur; cur += kDim;
        }
        o_wh = cur; cur += kBondIn * kBondHid;
        o_bh = cur; cur += kBondHid;
        o_wo = cur; cur += kBondHid * kSlots;
        o_bo = cur; cur += kSlots;
        total = cur;
    }
};

struct SpecSample {
    std::vector<uint8_t> tok;       // length L
    int charge = 2;
    int has_phospho = 0;
    std::vector<float> basic_pref;  // length L + 1
    int64_t ion_begin = 0;
    int64_t ion_end = 0;
};

struct SpecDataset {
    std::vector<SpecSample> pep;
    std::vector<int16_t> bond;      // size n_ions (1..L-1)
    std::vector<int8_t> slot;       // size n_ions (0..7)
    std::vector<float> share;       // size n_ions (observed y_i, sums to 1 per spectrum)
    std::vector<double> base_f;     // size n_ions (additive + tree logit)
};

CUPELLA_SPEC_CLONES inline void conv_fwd_32(
    const float* __restrict in, const float* __restrict W, const float* __restrict b,
    float* __restrict pre, float* __restrict out, int L, int dil = 1
) noexcept {
    for (int t = 0; t < L; ++t) {
        float* z = pre + t * kDim;
        for (int j = 0; j < kDim; ++j) z[j] = b[j];
        for (int k = 0; k < kKernel; ++k) {
            const int s = t + (k - kHalf) * dil;
            if (s < 0 || s >= L) continue;
            const float* x = in + s * kDim;
            const float* wk = W + k * kDim * kDim;
            for (int i = 0; i < kDim; i += 4) {
                const float x0 = x[i], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
                const float* w0 = wk + i * kDim;
                const float* w1 = w0 + kDim;
                const float* w2 = w1 + kDim;
                const float* w3 = w2 + kDim;
                for (int j = 0; j < kDim; ++j) z[j] += x0 * w0[j] + x1 * w1[j] + x2 * w2[j] + x3 * w3[j];
            }
        }
        const float* xi = in + t * kDim;
        float* o = out + t * kDim;
        for (int j = 0; j < kDim; ++j) o[j] = xi[j] + (z[j] > 0.0f ? z[j] : 0.0f);
    }
}

// The layout of the optimiser and of all gradients: in every matrix the weights into one output lie next to each other,
// everything else is as in the model. The backward pass visits outputs, and leaves out those that are switched off.
inline void to_columns(const float* __restrict W, float* __restrict T, int inputs, int outputs) noexcept {
    for (int i0 = 0; i0 < inputs; i0 += 16)
        for (int j = 0; j < outputs; ++j)
            for (int i = i0; i < std::min(inputs, i0 + 16); ++i) T[j * inputs + i] = W[i * outputs + j];
}

CUPELLA_SPEC_CLONES inline void conv_bwd_32(
    const float* __restrict in, const float* __restrict WT, const float* __restrict pre,
    const float* __restrict dout, float* __restrict din, float* __restrict dWT, float* __restrict db,
    float* __restrict dz_buf, int L, int dil = 1
) noexcept {
    for (int t = 0; t < L * kDim; ++t) {
        din[t] = dout[t];
        dz_buf[t] = pre[t] > 0.0f ? dout[t] : 0.0f;
    }
    for (int t = 0; t < L; ++t) {
        const float* dz = dz_buf + t * kDim;
        for (int j = 0; j < kDim; ++j) db[j] += dz[j];
    }
    for (int k = 0; k < kKernel; ++k) {
        for (int t = 0; t < L; ++t) {
            const int s = t + (k - kHalf) * dil;
            if (s < 0 || s >= L) continue;
            const float* x = in + s * kDim;
            const float* dz = dz_buf + t * kDim;
            for (int j = 0; j < kDim; ++j) {
                const float g = dz[j];
                if (g == 0.0f) continue;
                float* row = dWT + (k * kDim + j) * kDim;
                for (int i = 0; i < kDim; ++i) row[i] += g * x[i];
            }
        }
    }
    for (int t = 0; t < L; ++t) {
        const float* dz = dz_buf + t * kDim;
        for (int j = 0; j < kDim; j += 4) {
            int row[4], n = 0;
            for (int q = j; q < j + 4; ++q) if (dz[q] != 0.0f) row[n++] = q;
            if (n == 0) continue;
            const float g0 = dz[row[0]], g1 = n > 1 ? dz[row[1]] : 0.0f, g2 = n > 2 ? dz[row[2]] : 0.0f, g3 = n > 3 ? dz[row[3]] : 0.0f;
            for (int k = 0; k < kKernel; ++k) {
                const int s = t + (k - kHalf) * dil;
                if (s < 0 || s >= L) continue;
                float* dx = din + s * kDim;
                const float* w = WT + k * kDim * kDim;
                const float *r0 = w + row[0] * kDim, *r1 = w + row[n > 1 ? 1 : 0] * kDim, *r2 = w + row[n > 2 ? 2 : 0] * kDim, *r3 = w + row[n > 3 ? 3 : 0] * kDim;
                if (n == 1) for (int i = 0; i < kDim; ++i) dx[i] += g0 * r0[i];
                else if (n == 2) for (int i = 0; i < kDim; ++i) dx[i] += g0 * r0[i] + g1 * r1[i];
                else if (n == 3) for (int i = 0; i < kDim; ++i) dx[i] += g0 * r0[i] + g1 * r1[i] + g2 * r2[i];
                else for (int i = 0; i < kDim; ++i) dx[i] += g0 * r0[i] + g1 * r1[i] + g2 * r2[i] + g3 * r3[i];
            }
        }
    }
}

// Hidden layer and outputs of all bonds of a peptide. Every sum runs over the inputs in their order.
CUPELLA_SPEC_CLONES inline void bonds_fwd(const float* __restrict u, const float* __restrict Wh, const float* __restrict bh, const float* __restrict Wo, const float* __restrict bo,
                                          int n, float* __restrict hidden, float* __restrict out) noexcept {
    for (int b = 0; b < n; ++b) {
        for (int j = 0; j < kBondHid; ++j) hidden[b * kBondHid + j] = bh[j];
        for (int s = 0; s < kSlots; ++s) out[b * kSlots + s] = bo[s];
    }
    for (int i = 0; i < kBondIn; ++i) {
        const float* wi = Wh + i * kBondHid;
        for (int b = 0; b < n; ++b) {
            const float ui = u[b * kBondIn + i];
            float* h = hidden + b * kBondHid;
            for (int j = 0; j < kBondHid; ++j) h[j] += ui * wi[j];
        }
    }
    for (int k = 0; k < n * kBondHid; ++k) hidden[k] = hidden[k] < 0.0f ? 0.0f : hidden[k];
    for (int j = 0; j < kBondHid; ++j) {
        const float* wj = Wo + j * kSlots;
        for (int b = 0; b < n; ++b) {
            const float hj = hidden[b * kBondHid + j];
            float* o = out + b * kSlots;
            for (int s = 0; s < kSlots; ++s) o[s] += hj * wj[s];
        }
    }
}

// Backward through the two layers of one bond; all matrices in the layout of the optimiser.
CUPELLA_SPEC_CLONES inline void bond_bwd(const float* __restrict dout, const float* __restrict hidden, const float* __restrict u, const float* __restrict WhT, const float* __restrict WoT,
                                         float* __restrict dWhT, float* __restrict dbh, float* __restrict dWoT, float* __restrict du) noexcept {
    float dhid[kBondHid] = {};
    for (int s = 0; s < kSlots; ++s) {
        const float g = dout[s];
        if (g == 0.0f) continue;
        const float* w = WoT + s * kBondHid;
        float* dw = dWoT + s * kBondHid;
        for (int j = 0; j < kBondHid; ++j) {
            dw[j] += hidden[j] * g;
            dhid[j] += w[j] * g;
        }
    }
    for (int j = 0; j < kBondHid; ++j) {
        dhid[j] = hidden[j] <= 0.0f ? 0.0f : dhid[j];
        dbh[j] += dhid[j];
    }
    for (int i = 0; i < 4 * kDim; ++i) du[i] = 0.0f;
    for (int j = 0; j < kBondHid; ++j) {
        const float g = dhid[j];
        if (g == 0.0f) continue;
        const float* w = WhT + j * kBondIn;
        float* dw = dWhT + j * kBondIn;
        for (int i = 0; i < kBondIn; ++i) dw[i] += u[i] * g;
        for (int i = 0; i < 4 * kDim; ++i) du[i] += w[i] * g;
    }
}

// Mean over the batch of the gradients of all chunks, added in their order; returns the sum of squares.
CUPELLA_SPEC_CLONES inline double reduce_chunks(const float* __restrict chunks, size_t stride, size_t lo, size_t hi, float scale, float* __restrict grad) noexcept {
    double squares = 0.0;
    for (size_t a = lo; a < hi; a += 512) {
        const size_t n = std::min<size_t>(512, hi - a);
        float sum[512] = {};
        for (size_t c = 0; c < static_cast<size_t>(kChunks); ++c) {
            const float* g = chunks + c * stride + a;
            for (size_t p = 0; p < n; ++p) sum[p] += g[p];
        }
        for (size_t p = 0; p < n; ++p) grad[a + p] = sum[p] * scale;
        for (size_t p = 0; p < n; ++p) squares += static_cast<double>(grad[a + p]) * static_cast<double>(grad[a + p]);
    }
    return squares;
}

struct AdamStep { float rate, bias_mean, bias_square, decay; };

CUPELLA_SPEC_CLONES inline void adam_update(const AdamStep& a, float clip, bool clipped, const float* __restrict grad, size_t lo, size_t hi,
                                            float* __restrict mean, float* __restrict square, float* __restrict w) noexcept {
    constexpr float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    for (size_t p = lo; p < hi; ++p) {
        const float g = clipped ? grad[p] * clip : grad[p];
        mean[p] = b1 * mean[p] + (1.0f - b1) * g;
        square[p] = b2 * square[p] + (1.0f - b2) * g * g;
        const float mh = mean[p] / a.bias_mean;
        const float vh = square[p] / a.bias_square;
        w[p] = w[p] * a.decay - a.rate * mh / (std::sqrt(vh) + eps);
    }
}

struct Scratch {
    std::vector<float> act;
    std::vector<float> pre;
    std::vector<float> pref;
    std::vector<float> bond_u;
    std::vector<float> bond_h;
    std::vector<float> bond_out;
    std::vector<float> d_act, d_nxt, dz, d_pref_n, d_suff_c;

    void ensure(int L) {
        const size_t n = static_cast<size_t>(std::max(2, L));
        if (act.size() < (kDepth + 1) * n * kDim) {
            act.resize((kDepth + 1) * n * kDim);
            pre.resize(kDepth * n * kDim);
            pref.resize((n + 1) * kDim);
            bond_u.resize(n * kBondIn);
            bond_h.resize(n * kBondHid);
            bond_out.resize(n * kSlots);
            d_act.resize(n * kDim);
            d_nxt.resize(n * kDim);
            dz.resize(n * kDim);
            d_pref_n.resize(n * kDim);
            d_suff_c.resize(n * kDim);
        }
    }
};

struct SpecConvModel {
    static constexpr Layout kLay{};
    bool valid = false;
    int epochs_trained = 0;
    double loss_start = 0.0;
    double loss_end = 0.0;
    double angle_tree = 0.0;
    double angle_end = 0.0;
    std::vector<float> params;

    inline void forward_peptide(
        const uint8_t* tok, int L, int charge, int has_phospho, const float* basic_pref, Scratch& sc
    ) const noexcept {
        sc.ensure(L);
        const float* P = params.data();
        const int zi = std::clamp(charge - 1, 0, kCharges - 1);
        const float* ez = P + kLay.o_z + zi * kDim;
        float* a0 = sc.act.data();
        for (int t = 0; t < L; ++t) {
            const float* et = P + kLay.o_tok + static_cast<int>(tok[t]) * kDim;
            const float* en = P + kLay.o_pn + std::min(t, kPos - 1) * kDim;
            const float* ec = P + kLay.o_pc + std::min(L - 1 - t, kPos - 1) * kDim;
            float* dst = a0 + t * kDim;
            for (int j = 0; j < kDim; ++j) dst[j] = et[j] + en[j] + ec[j] + ez[j];
        }
        for (int d = 0; d < kDepth; ++d) {
            conv_fwd_32(sc.act.data() + d * L * kDim, P + kLay.o_cw[d], P + kLay.o_cb[d],
                        sc.pre.data() + d * L * kDim, sc.act.data() + (d + 1) * L * kDim, L, kDilations[d]);
        }
        const float* h = sc.act.data() + kDepth * L * kDim;
        float* pf = sc.pref.data();
        std::fill(pf, pf + kDim, 0.0f);
        for (int t = 0; t < L; ++t) {
            const float* ht = h + t * kDim;
            const float* prev = pf + t * kDim;
            float* cur = pf + (t + 1) * kDim;
            for (int j = 0; j < kDim; ++j) cur[j] = prev[j] + ht[j];
        }
        const float* pf_tot = pf + L * kDim;
        const float basic_all = basic_pref[L];
        const float inv_L = 1.0f / static_cast<float>(L);
        const float len_f = (static_cast<float>(L) - 12.0f) * 0.1f;
        const float z2 = (charge == 2) ? 1.0f : 0.0f;
        const float z3 = (charge == 3) ? 1.0f : 0.0f;
        const float z4 = (charge >= 4) ? 1.0f : 0.0f;
        const float mob = (static_cast<float>(charge) - basic_all) * 0.5f;
        const float ph_f = has_phospho ? 1.0f : 0.0f;

        const float* Wh = P + kLay.o_wh;
        const float* bh = P + kLay.o_bh;
        const float* Wo = P + kLay.o_wo;
        const float* bo = P + kLay.o_bo;

        for (int bond = 1; bond < L; ++bond) {
            const int bi = bond - 1;
            float* u = sc.bond_u.data() + bi * kBondIn;
            const float* hn1 = h + (bond - 1) * kDim;
            const float* hc1 = h + bond * kDim;
            const float* pfn = pf + bond * kDim;
            const float inv_n = 1.0f / static_cast<float>(bond);
            const float inv_c = 1.0f / static_cast<float>(L - bond);
            for (int j = 0; j < kDim; ++j) {
                u[j] = hn1[j];
                u[kDim + j] = hc1[j];
                u[2 * kDim + j] = pfn[j] * inv_n;
                u[3 * kDim + j] = (pf_tot[j] - pfn[j]) * inv_c;
            }
            const float bn = basic_pref[bond];
            const float bc = basic_all - bn;
            float* g = u + 4 * kDim;
            g[0] = static_cast<float>(bond) * inv_L;
            g[1] = len_f; g[2] = z2; g[3] = z3; g[4] = z4;
            g[5] = mob; g[6] = (bn - bc) * 0.5f; g[7] = ph_f;
        }
        bonds_fwd(sc.bond_u.data(), Wh, bh, Wo, bo, L - 1, sc.bond_h.data(), sc.bond_out.data());
    }
};

// Weights or gradients from the layout of the model to that of the optimiser, and back.
inline void change_layout(const float* from, float* to, bool to_optimiser) {
    constexpr Layout lay{};
    std::memcpy(to, from, static_cast<size_t>(lay.total) * sizeof(float));
    for (int d = 0; d < kDepth; ++d)
        for (int k = 0; k < kKernel; ++k) to_columns(from + lay.o_cw[d] + k * kDim * kDim, to + lay.o_cw[d] + k * kDim * kDim, kDim, kDim);
    const auto turn = [&](int at, int inputs, int outputs) { to_columns(from + at, to + at, to_optimiser ? inputs : outputs, to_optimiser ? outputs : inputs); };
    turn(lay.o_wh, kBondIn, kBondHid);
    turn(lay.o_wo, kBondHid, kSlots);
}

// `columns` holds the weights in the layout of the optimiser, and so does `grad` the gradient.
inline double backward_sample(
    const SpecConvModel& mdl, const float* columns,
    const SpecDataset& ds, size_t idx, Scratch& sc, float* __restrict grad
) noexcept {
    constexpr Layout kLay{};
    const SpecSample& sp = ds.pep[idx];
    const int L = static_cast<int>(sp.tok.size());
    if (L < 2 || sp.ion_end <= sp.ion_begin) return 0.0;
    mdl.forward_peptide(sp.tok.data(), L, sp.charge, sp.has_phospho, sp.basic_pref.data(), sc);

    const int64_t a = sp.ion_begin, e = sp.ion_end;
    const int n_i = static_cast<int>(e - a);
    double top = -std::numeric_limits<double>::infinity();
    for (int64_t i = a; i < e; ++i) {
        const int bi = static_cast<int>(ds.bond[static_cast<size_t>(i)]) - 1;
        const int sl = static_cast<int>(ds.slot[static_cast<size_t>(i)]);
        const double fi = ds.base_f[static_cast<size_t>(i)] + static_cast<double>(sc.bond_out[bi * kSlots + sl]);
        top = std::max(top, fi);
    }
    double sum_exp = 0.0;
    std::array<double, 512> p_stack{};
    std::vector<double> p_heap;
    double* p = (n_i <= 512) ? p_stack.data() : (p_heap.resize(static_cast<size_t>(n_i)), p_heap.data());
    for (int64_t i = a; i < e; ++i) {
        const int bi = static_cast<int>(ds.bond[static_cast<size_t>(i)]) - 1;
        const int sl = static_cast<int>(ds.slot[static_cast<size_t>(i)]);
        const double fi = ds.base_f[static_cast<size_t>(i)] + static_cast<double>(sc.bond_out[bi * kSlots + sl]);
        const double ev = std::exp(fi - top);
        p[i - a] = ev;
        sum_exp += ev;
    }
    const double inv_sum = 1.0 / std::max(1e-300, sum_exp);
    double ce = 0.0, s_cos = 0.0;
    for (int k = 0; k < n_i; ++k) {
        p[k] *= inv_sum;
        const double yk = static_cast<double>(ds.share[static_cast<size_t>(a + k)]);
        if (yk > 0.0) {
            ce -= yk * std::log(std::max(p[k], 1e-300));
            s_cos += std::sqrt(std::max(0.0, p[k]) * yk);
        }
    }
    const double loss = 0.5 * ce + (1.0 - s_cos);

    std::fill(sc.bond_out.begin(), sc.bond_out.begin() + static_cast<size_t>(L - 1) * kSlots, 0.0f);
    for (int k = 0; k < n_i; ++k) {
        const double pk = p[k];
        const double yk = static_cast<double>(ds.share[static_cast<size_t>(a + k)]);
        const double sq = (yk > 0.0 && pk > 1e-30) ? std::sqrt(pk * yk) : 0.0;
        const float gf = static_cast<float>(0.5 * (pk - yk) + 0.5 * (s_cos * pk - sq));
        const int bi = static_cast<int>(ds.bond[static_cast<size_t>(a + k)]) - 1;
        const int sl = static_cast<int>(ds.slot[static_cast<size_t>(a + k)]);
        sc.bond_out[bi * kSlots + sl] += gf;
    }

    float* dbo = grad + kLay.o_bo;

    std::fill(sc.d_act.begin(), sc.d_act.begin() + static_cast<size_t>(L) * kDim, 0.0f);
    std::fill(sc.d_pref_n.begin(), sc.d_pref_n.begin() + static_cast<size_t>(L) * kDim, 0.0f);
    std::fill(sc.d_suff_c.begin(), sc.d_suff_c.begin() + static_cast<size_t>(L) * kDim, 0.0f);

    for (int bond = 1; bond < L; ++bond) {
        const int bi = bond - 1;
        const float* dout = sc.bond_out.data() + bi * kSlots;
        bool any = false;
        for (int s = 0; s < kSlots; ++s) {
            if (dout[s] != 0.0f) { any = true; dbo[s] += dout[s]; }
        }
        if (!any) continue;
        std::array<float, 4 * kDim> du;
        bond_bwd(dout, sc.bond_h.data() + bi * kBondHid, sc.bond_u.data() + bi * kBondIn, columns + kLay.o_wh, columns + kLay.o_wo,
                 grad + kLay.o_wh, grad + kLay.o_bh, grad + kLay.o_wo, du.data());
        float* d_hn1 = sc.d_act.data() + (bond - 1) * kDim;
        float* d_hc1 = sc.d_act.data() + bond * kDim;
        float* d_pn = sc.d_pref_n.data() + bi * kDim;
        float* d_sc = sc.d_suff_c.data() + bi * kDim;
        const float inv_n = 1.0f / static_cast<float>(bond);
        const float inv_c = 1.0f / static_cast<float>(L - bond);
        for (int j = 0; j < kDim; ++j) {
            d_hn1[j] += du[static_cast<size_t>(j)];
            d_hc1[j] += du[static_cast<size_t>(kDim + j)];
            d_pn[j] = du[static_cast<size_t>(2 * kDim + j)] * inv_n;
            d_sc[j] = du[static_cast<size_t>(3 * kDim + j)] * inv_c;
        }
    }

    std::array<float, kDim> run_n{};
    for (int s = L - 2; s >= 0; --s) {
        const float* d_pn = sc.d_pref_n.data() + s * kDim;
        float* ds_act = sc.d_act.data() + s * kDim;
        for (int j = 0; j < kDim; ++j) {
            run_n[static_cast<size_t>(j)] += d_pn[j];
            ds_act[j] += run_n[static_cast<size_t>(j)];
        }
    }
    std::array<float, kDim> run_c{};
    for (int s = 1; s < L; ++s) {
        const float* d_sc = sc.d_suff_c.data() + (s - 1) * kDim;
        float* ds_act = sc.d_act.data() + s * kDim;
        for (int j = 0; j < kDim; ++j) {
            run_c[static_cast<size_t>(j)] += d_sc[j];
            ds_act[j] += run_c[static_cast<size_t>(j)];
        }
    }

    for (int d = kDepth - 1; d >= 0; --d) {
        conv_bwd_32(sc.act.data() + d * L * kDim, columns + kLay.o_cw[d], sc.pre.data() + d * L * kDim,
                    sc.d_act.data(), sc.d_nxt.data(), grad + kLay.o_cw[d], grad + kLay.o_cb[d], sc.dz.data(), L, kDilations[d]);
        std::copy(sc.d_nxt.begin(), sc.d_nxt.begin() + static_cast<size_t>(L) * kDim, sc.d_act.begin());
    }
    const int zi = std::clamp(sp.charge - 1, 0, kCharges - 1);
    float* dez = grad + kLay.o_z + zi * kDim;
    for (int t = 0; t < L; ++t) {
        const float* da = sc.d_act.data() + t * kDim;
        float* det = grad + kLay.o_tok + static_cast<int>(sp.tok[static_cast<size_t>(t)]) * kDim;
        float* den = grad + kLay.o_pn + std::min(t, kPos - 1) * kDim;
        float* dec = grad + kLay.o_pc + std::min(L - 1 - t, kPos - 1) * kDim;
        for (int j = 0; j < kDim; ++j) {
            det[j] += da[j]; den[j] += da[j]; dec[j] += da[j]; dez[j] += da[j];
        }
    }
    return loss;
}

inline std::pair<double, double> eval_dataset(
    const SpecConvModel& mdl, const SpecDataset& ds, bool use_net, [[maybe_unused]] int n_threads
) {
    const size_t n = ds.pep.size();
    if (n == 0) return {0.0, 0.0};
    [[maybe_unused]] const int nt = std::max(1, n_threads);
    std::vector<double> losses(n, 0.0), angles(n, 0.0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        Scratch sc;
        std::vector<double> p_buf;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t idx = 0; idx < static_cast<int64_t>(n); ++idx) {
            const SpecSample& sp = ds.pep[static_cast<size_t>(idx)];
            const int L = static_cast<int>(sp.tok.size());
            if (L < 2 || sp.ion_end <= sp.ion_begin) continue;
            if (use_net) mdl.forward_peptide(sp.tok.data(), L, sp.charge, sp.has_phospho, sp.basic_pref.data(), sc);
            const int64_t a = sp.ion_begin, e = sp.ion_end;
            const size_t ni = static_cast<size_t>(e - a);
            p_buf.resize(ni);
            double top = -std::numeric_limits<double>::infinity();
            for (int64_t i = a; i < e; ++i) {
                const int bi = static_cast<int>(ds.bond[static_cast<size_t>(i)]) - 1;
                const int sl = static_cast<int>(ds.slot[static_cast<size_t>(i)]);
                const double fi = ds.base_f[static_cast<size_t>(i)] + (use_net ? static_cast<double>(sc.bond_out[bi * kSlots + sl]) : 0.0);
                p_buf[static_cast<size_t>(i - a)] = fi;
                top = std::max(top, fi);
            }
            double sum = 0.0;
            for (size_t k = 0; k < ni; ++k) { p_buf[k] = std::exp(p_buf[k] - top); sum += p_buf[k]; }
            const double inv = 1.0 / std::max(1e-300, sum);
            double ce = 0.0, s_cos = 0.0;
            for (size_t k = 0; k < ni; ++k) {
                const double pk = p_buf[k] * inv;
                const double yk = static_cast<double>(ds.share[static_cast<size_t>(a) + k]);
                if (yk > 0.0) {
                    ce -= yk * std::log(std::max(pk, 1e-300));
                    s_cos += std::sqrt(std::max(0.0, pk) * yk);
                }
            }
            losses[static_cast<size_t>(idx)] = 0.5 * ce + (1.0 - s_cos);
            angles[static_cast<size_t>(idx)] = 1.0 - 2.0 * std::acos(std::clamp(s_cos, 0.0, 1.0)) / 3.14159265358979323846;
        }
    }
    double lsum = 0.0, asum = 0.0;
    for (size_t i = 0; i < n; ++i) { lsum += losses[i]; asum += angles[i]; }
    return {lsum / static_cast<double>(n), asum / static_cast<double>(n)};
}

inline SpecConvModel fit_spec_conv(
    const SpecDataset& train, const SpecDataset& val, int n_threads, int epochs = 8
) {
    constexpr Layout kLay{};
    SpecConvModel m;
    if (train.pep.size() < 200 || val.pep.size() < 40) return m;

    std::vector<size_t> tr_ord(train.pep.size());
    std::iota(tr_ord.begin(), tr_ord.end(), 0);
    auto canon_less = [&](size_t a, size_t b) {
        const auto& sa = train.pep[a];
        const auto& sb = train.pep[b];
        if (sa.tok.size() != sb.tok.size()) return sa.tok.size() < sb.tok.size();
        const int cmp = sa.tok.empty() ? 0 : std::memcmp(sa.tok.data(), sb.tok.data(), sa.tok.size());
        if (cmp != 0) return cmp < 0;
        if (sa.charge != sb.charge) return sa.charge < sb.charge;
        const int64_t na = sa.ion_end - sa.ion_begin, nb = sb.ion_end - sb.ion_begin;
        if (na != nb) return na < nb;
        for (int64_t k = 0; k < na; ++k) {
            const float ya = train.share[static_cast<size_t>(sa.ion_begin + k)];
            const float yb = train.share[static_cast<size_t>(sb.ion_begin + k)];
            if (ya != yb) return ya < yb;
            const double fa = train.base_f[static_cast<size_t>(sa.ion_begin + k)];
            const double fb = train.base_f[static_cast<size_t>(sb.ion_begin + k)];
            if (fa != fb) return fa < fb;
        }
        return false;
    };
    std::sort(tr_ord.begin(), tr_ord.end(), canon_less);

    m.params.assign(static_cast<size_t>(kLay.total), 0.0f);
    auto init_range = [&](int off, int cnt, float scale, uint64_t salt) {
        for (int i = 0; i < cnt; ++i) {
            const uint64_t r1 = mix64(salt + 2ULL * static_cast<uint64_t>(i));
            const uint64_t r2 = mix64(salt + 2ULL * static_cast<uint64_t>(i) + 1ULL);
            const double u1 = std::max(1e-12, (static_cast<double>(r1 >> 11) + 0.5) * (1.0 / 9007199254740992.0));
            const double u2 = (static_cast<double>(r2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
            m.params[static_cast<size_t>(off + i)] = static_cast<float>(z * scale);
        }
    };
    init_range(kLay.o_tok, kTokens * kDim, 0.12f, 0x310000ULL);
    init_range(kLay.o_pn, kPos * kDim, 0.06f, 0x320000ULL);
    init_range(kLay.o_pc, kPos * kDim, 0.06f, 0x330000ULL);
    init_range(kLay.o_z, kCharges * kDim, 0.08f, 0x340000ULL);
    const float cs = std::sqrt(1.0f / static_cast<float>(kKernel * kDim));
    for (int d = 0; d < kDepth; ++d)
        init_range(kLay.o_cw[d], kKernel * kDim * kDim, cs, 0x350000ULL + static_cast<uint64_t>(d) * 0x10000ULL);
    init_range(kLay.o_wh, kBondIn * kBondHid, std::sqrt(2.0f / static_cast<float>(kBondIn)), 0x380000ULL);

    auto [base_loss, base_ang] = eval_dataset(m, val, false, n_threads);
    m.loss_start = base_loss;
    m.loss_end = base_loss;
    m.angle_tree = base_ang;
    m.angle_end = base_ang;

    std::vector<float> best_params = m.params;
    double best_loss = base_loss;
    double best_ang = base_ang;
    int best_epoch = 0;

    std::vector<float> adam_m(static_cast<size_t>(kLay.total), 0.0f);
    std::vector<float> adam_v(static_cast<size_t>(kLay.total), 0.0f);
    std::vector<float> chunk_grads(static_cast<size_t>(kChunks) * static_cast<size_t>(kLay.total), 0.0f);
    std::vector<float> grad(static_cast<size_t>(kLay.total), 0.0f);
    std::vector<float> columns(static_cast<size_t>(kLay.total), 0.0f), ordered(static_cast<size_t>(kLay.total), 0.0f);
    change_layout(m.params.data(), columns.data(), true);
    std::vector<Scratch> scratch(static_cast<size_t>(kChunks));
    constexpr size_t n_par = static_cast<size_t>(kLay.total);
    constexpr int64_t kParts = 64;                  // of the parameters, for the threads; the sums do not depend on it
    std::array<double, static_cast<size_t>(kParts)> squares{};
    const auto part = [](int64_t q) { return n_par * static_cast<size_t>(q) / static_cast<size_t>(kParts); };
    std::vector<size_t> shuf(tr_ord.size());
    [[maybe_unused]] const int nt = std::max(1, std::min(n_threads, kChunks));
    int step_t = 0;

    const double all_steps = static_cast<double>(epochs) * static_cast<double>((tr_ord.size() + static_cast<size_t>(kBatch) - 1) / static_cast<size_t>(kBatch));

    for (int ep = 1; ep <= epochs; ++ep) {
        std::vector<std::pair<uint64_t, size_t>> keyed(tr_ord.size());
        const uint64_t ep_salt = mix64(0x5EC0C047ULL ^ static_cast<uint64_t>(ep));
        for (size_t i = 0; i < tr_ord.size(); ++i)
            keyed[i] = {mix64(ep_salt + static_cast<uint64_t>(i)), tr_ord[i]};
        std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < keyed.size(); ++i) shuf[i] = keyed[i].second;

        constexpr double top = 6.4e-3;
        constexpr float wd = 1e-4f, b1 = 0.9f, b2 = 0.999f;

        for (size_t b0 = 0; b0 < shuf.size(); b0 += kBatch) {
            const size_t b_end = std::min(shuf.size(), b0 + static_cast<size_t>(kBatch));
            const size_t b_len = b_end - b0;
            const float lr = static_cast<float>(one_cycle(top, step_t, all_steps));
            ++step_t;
            const float bc1 = 1.0f - std::pow(b1, static_cast<float>(step_t));
            const float bc2 = 1.0f - std::pow(b2, static_cast<float>(step_t));
            const AdamStep adam{lr, bc1, bc2, 1.0f - lr * wd};
            const float inv_b = 1.0f / static_cast<float>(b_len);
            float clip = 1.0f;
            bool clipped = false;
#ifdef _OPENMP
            #pragma omp parallel num_threads(nt)
#endif
            {
#ifdef _OPENMP
                #pragma omp for schedule(static, 1)
#endif
                for (int c = 0; c < kChunks; ++c) {
                    const size_t c0 = b0 + (b_len * static_cast<size_t>(c)) / kChunks;
                    const size_t c1 = b0 + (b_len * static_cast<size_t>(c + 1)) / kChunks;
                    float* cg = chunk_grads.data() + static_cast<size_t>(c) * n_par;
                    std::fill(cg, cg + n_par, 0.0f);
                    for (size_t q = c0; q < c1; ++q)
                        backward_sample(m, columns.data(), train, shuf[q], scratch[static_cast<size_t>(c)], cg);
                }
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int64_t q = 0; q < kParts; ++q) squares[static_cast<size_t>(q)] = reduce_chunks(chunk_grads.data(), n_par, part(q), part(q + 1), inv_b, grad.data());
#ifdef _OPENMP
                #pragma omp single
#endif
                {
                    // The norm is a single-precision sum in the order of the model's parameters. Its rounding is below 1% of
                    // it, so that order matters only for a norm this close to the limit or above.
                    double about = 0.0;
                    for (double v : squares) about += v;
                    if (!(about < 4.0 * 0.98)) {
                        change_layout(grad.data(), ordered.data(), false);
                        float gnorm2 = 0.0f;
                        for (float gv : ordered) gnorm2 += gv * gv;
                        clipped = gnorm2 > 4.0f;
                        if (clipped) clip = 2.0f / std::sqrt(gnorm2);
                    }
                }
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int64_t q = 0; q < kParts; ++q) adam_update(adam, clip, clipped, grad.data(), part(q), part(q + 1), adam_m.data(), adam_v.data(), columns.data());
            }
            change_layout(columns.data(), m.params.data(), false);
        }

        auto [vl, va] = eval_dataset(m, val, true, n_threads);
        if (std::isfinite(vl) && vl < best_loss) {
            best_loss = vl;
            best_ang = va;
            best_params = m.params;
            best_epoch = ep;
        }
    }

    if (best_epoch > 0 && best_loss + 5e-4 < base_loss) {
        m.params = std::move(best_params);
        m.valid = true;
        m.epochs_trained = best_epoch;
        m.loss_end = best_loss;
        m.angle_end = best_ang;
    } else {
        m.params.clear();
        m.valid = false;
    }
    return m;
}

} // namespace spec_net
} // namespace cupella

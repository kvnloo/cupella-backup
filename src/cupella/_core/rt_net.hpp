#pragma once
// Small 1D convolutional network that learns retention-time residuals directly from peptide sequences on one run.
//
// Architecture: residue + terminal-position embeddings (64 ch) -> 3 residual 1D convolutions (kernel 5, ReLU, no norm)
// -> sum/10 and max pooling concatenated with standardized global features -> hidden layer (128, ReLU) -> scalar residual.
// Trained with smooth-L1 loss (beta = 0.05 in residual SD units) and AdamW, early-stopped on held-out peptide families.
// Batch gradients reduce across 16 fixed deterministic chunks, so 1 thread and N threads produce bit-identical weights.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && !defined(__SANITIZE_ADDRESS__)
#define CUPELLA_RT_CLONES __attribute__((target_clones("default", "avx2", "avx512f"), noinline))
#else
#define CUPELLA_RT_CLONES
#endif

namespace cupella {
namespace rt_net {

constexpr int kDim = 64;
constexpr int kKernel = 5;
constexpr int kHalf = kKernel / 2;
constexpr int kDepth = 3;
constexpr int kTokens = 25;         // 0=pad, 1..20=AA, 21=M(ox), 22=pS, 23=pT, 24=pY
constexpr int kPos = 10;            // distance from N- and C-terminus, clamped to 0..9
constexpr int kHid = 128;
constexpr int kBatch = 256;
constexpr int kChunks = 16;         // fixed reduction chunks -> bit-identical 1t == Nt

inline uint8_t aa_token(char c) noexcept {
    static constexpr std::array<uint8_t, 128> kMap = []() {
        std::array<uint8_t, 128> t{};
        const char* aa = "ACDEFGHIKLMNPQRSTVWY";
        for (int i = 0; i < 20; ++i) t[static_cast<unsigned char>(aa[i])] = static_cast<uint8_t>(i + 1);
        return t;
    }();
    const unsigned char u = static_cast<unsigned char>(c);
    return u < 128 ? kMap[u] : 0;
}

inline uint64_t mix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_tokens(const uint8_t* tok, int len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(tok[i]);
        h *= 1099511628211ULL;
    }
    return mix64(h ^ static_cast<uint64_t>(len));
}

// Flat packed token sequences.
struct TokenBank {
    std::vector<uint8_t> tok;
    std::vector<int32_t> off;       // size n + 1
    std::vector<uint64_t> hash;     // canonical per-sequence hash

    static TokenBank build(const std::vector<std::string>& seqs, const int16_t* mod_pos = nullptr, const uint8_t* mod_type = nullptr) {
        TokenBank b;
        const size_t n = seqs.size();
        b.off.resize(n + 1, 0);
        size_t total = 0;
        for (size_t i = 0; i < n; ++i) {
            total += seqs[i].size();
            b.off[i + 1] = static_cast<int32_t>(total);
        }
        b.tok.resize(total, 0);
        b.hash.resize(n, 0);
        for (size_t i = 0; i < n; ++i) {
            const std::string& s = seqs[i];
            const int L = static_cast<int>(s.size());
            uint8_t* dst = b.tok.data() + b.off[i];
            for (int t = 0; t < L; ++t) dst[t] = aa_token(s[static_cast<size_t>(t)]);
            if (mod_pos != nullptr && mod_type != nullptr) {
                for (int m = 0; m < 2; ++m) {
                    const int p = static_cast<int>(mod_pos[2 * i + m]);
                    const uint8_t mt = mod_type[2 * i + m];
                    if (p < 0 || p >= L || mt == 0) continue;
                    if (mt == 1 && s[static_cast<size_t>(p)] == 'M') dst[p] = 21;
                    else if (mt == 2 || mt == 3) {
                        const char c = s[static_cast<size_t>(p)];
                        if (c == 'S') dst[p] = 22;
                        else if (c == 'T') dst[p] = 23;
                        else if (c == 'Y') dst[p] = 24;
                    }
                }
            }
            b.hash[i] = hash_tokens(dst, L);
        }
        return b;
    }
};

// Vectorized 1D conv forward: z[t][j] = b[j] + sum_{k, i} in[t+k-2][i] * W[k][i][j], a[t][j] = relu(z[t][j]), out = in + a.
CUPELLA_RT_CLONES inline void conv_fwd(const float* __restrict in, const float* __restrict W, const float* __restrict b,
                                       float* __restrict pre, float* __restrict out, int L) noexcept {
    for (int t = 0; t < L; ++t) {
        float* z = pre + t * kDim;
        for (int j = 0; j < kDim; ++j) z[j] = b[j];
        for (int k = 0; k < kKernel; ++k) {
            const int s = t + k - kHalf;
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

inline void transpose_conv_w(const float* __restrict W, float* __restrict WT) noexcept {
    for (int k = 0; k < kKernel; ++k) {
        const float* wk = W + k * kDim * kDim;
        float* wtk = WT + k * kDim * kDim;
        for (int i = 0; i < kDim; ++i)
            for (int j = 0; j < kDim; ++j)
                wtk[j * kDim + i] = wk[i * kDim + j];
    }
}

// Backward through residual conv + ReLU: given d_out[L][D] and WT[k][j][i] = W[k][i][j], accumulates dW, db and writes d_in[L][D].
CUPELLA_RT_CLONES inline void conv_bwd(const float* __restrict in, const float* __restrict pre, const float* __restrict WT,
                                       const float* __restrict d_out, float* __restrict d_in,
                                       float* __restrict dW, float* __restrict db, float* __restrict dz_buf, int L) noexcept {
    for (int t = 0; t < L; ++t) {
        const float* z = pre + t * kDim;
        const float* go = d_out + t * kDim;
        float* dz = dz_buf + t * kDim;
        float* gi = d_in + t * kDim;
        for (int j = 0; j < kDim; ++j) {
            gi[j] = go[j];                  // residual skip path
            const float g = z[j] > 0.0f ? go[j] : 0.0f;
            dz[j] = g;
            db[j] += g;
        }
    }
    // dW[k][i][j] += sum_t in[t+k-2][i] * dz[t][j]
    for (int k = 0; k < kKernel; ++k) {
        float* dwk = dW + k * kDim * kDim;
        for (int t = 0; t < L; ++t) {
            const int s = t + k - kHalf;
            if (s < 0 || s >= L) continue;
            const float* x = in + s * kDim;
            const float* dz = dz_buf + t * kDim;
            for (int i = 0; i < kDim; i += 4) {
                const float x0 = x[i], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
                float* r0 = dwk + i * kDim;
                float* r1 = r0 + kDim;
                float* r2 = r1 + kDim;
                float* r3 = r2 + kDim;
                for (int j = 0; j < kDim; ++j) {
                    const float g = dz[j];
                    r0[j] += x0 * g; r1[j] += x1 * g; r2[j] += x2 * g; r3[j] += x3 * g;
                }
            }
        }
    }
    // d_in[s][i] += sum_{k, j} WT[k][j][i] * dz[s-k+2][j]
    for (int s = 0; s < L; ++s) {
        float* gi = d_in + s * kDim;
        for (int k = 0; k < kKernel; ++k) {
            const int t = s - k + kHalf;
            if (t < 0 || t >= L) continue;
            const float* dz = dz_buf + t * kDim;
            const float* wtk = WT + k * kDim * kDim;
            for (int j = 0; j < kDim; j += 4) {
                const float g0 = dz[j], g1 = dz[j + 1], g2 = dz[j + 2], g3 = dz[j + 3];
                const float* r0 = wtk + j * kDim;
                const float* r1 = r0 + kDim;
                const float* r2 = r1 + kDim;
                const float* r3 = r2 + kDim;
                for (int i = 0; i < kDim; ++i) gi[i] += g0 * r0[i] + g1 * r1[i] + g2 * r2[i] + g3 * r3[i];
            }
        }
    }
}

struct Layout {
    int n_global = 0;
    int head_in = 0;
    size_t off_aa = 0, off_front = 0, off_back = 0;
    std::array<size_t, kDepth> off_w{}, off_b{};
    size_t off_h1 = 0, off_hb1 = 0, off_h2 = 0, off_hb2 = 0;
    size_t total = 0;

    explicit Layout(int g = 0) : n_global(g), head_in(2 * kDim + g) {
        size_t p = 0;
        off_aa = p; p += kTokens * kDim;
        off_front = p; p += kPos * kDim;
        off_back = p; p += kPos * kDim;
        for (int l = 0; l < kDepth; ++l) {
            off_w[static_cast<size_t>(l)] = p; p += kKernel * kDim * kDim;
            off_b[static_cast<size_t>(l)] = p; p += kDim;
        }
        off_h1 = p; p += static_cast<size_t>(head_in) * kHid;
        off_hb1 = p; p += kHid;
        off_h2 = p; p += kHid;
        off_hb2 = p; p += 1;
        total = p;
    }
};

struct Scratch {
    std::vector<float> h[kDepth + 1];
    std::vector<float> pre[kDepth];
    std::vector<float> d_cur, d_next, dz;
    std::vector<float> u;
    std::array<float, kHid> q_pre{}, q_act{};
    std::array<int, kDim> argmax{};

    void ensure(int L, int head_in) {
        const size_t need = static_cast<size_t>(std::max(1, L)) * kDim;
        if (h[0].size() < need) {
            for (int l = 0; l <= kDepth; ++l) h[l].resize(need);
            for (int l = 0; l < kDepth; ++l) pre[l].resize(need);
            d_cur.resize(need); d_next.resize(need); dz.resize(need);
        }
        if (static_cast<int>(u.size()) < head_in) u.resize(static_cast<size_t>(head_in));
    }
};

struct RtConvModel {
    Layout lay;
    std::vector<float> w;           // empty if valid == false
    std::vector<float> g_mu, g_inv_sd;
    double y_scale = 1.0;
    bool valid = false;
    int epochs_trained = 0;
    double loss_start = 0.0;
    double loss_best = 0.0;

    float forward_one(const uint8_t* tok, int L, const float* g_raw, Scratch& sc) const noexcept {
        sc.ensure(L, lay.head_in);
        const float* E_aa = w.data() + lay.off_aa;
        const float* E_fr = w.data() + lay.off_front;
        const float* E_bk = w.data() + lay.off_back;
        float* h0 = sc.h[0].data();
        for (int t = 0; t < L; ++t) {
            const uint8_t tk = tok[t] < kTokens ? tok[t] : 0;
            const int pf = std::min(t, kPos - 1);
            const int pb = std::min(L - 1 - t, kPos - 1);
            const float* ea = E_aa + tk * kDim;
            const float* ef = E_fr + pf * kDim;
            const float* eb = E_bk + pb * kDim;
            float* dst = h0 + t * kDim;
            if (tk == 0) {
                for (int j = 0; j < kDim; ++j) dst[j] = ef[j] + eb[j];
            } else {
                for (int j = 0; j < kDim; ++j) dst[j] = ea[j] + ef[j] + eb[j];
            }
        }
        for (int l = 0; l < kDepth; ++l) {
            conv_fwd(sc.h[l].data(), w.data() + lay.off_w[static_cast<size_t>(l)],
                     w.data() + lay.off_b[static_cast<size_t>(l)], sc.pre[l].data(), sc.h[l + 1].data(), L);
        }
        const float* hl = sc.h[kDepth].data();
        float* u = sc.u.data();
        for (int j = 0; j < kDim; ++j) {
            float sum = 0.0f;
            float mx = -std::numeric_limits<float>::infinity();
            int am = 0;
            for (int t = 0; t < L; ++t) {
                const float v = hl[t * kDim + j];
                sum += v;
                if (v > mx) { mx = v; am = t; }
            }
            u[j] = sum * 0.1f;
            u[kDim + j] = L > 0 ? mx : 0.0f;
            sc.argmax[static_cast<size_t>(j)] = am;
        }
        for (int g = 0; g < lay.n_global; ++g) {
            const float v = (g_raw[g] - g_mu[static_cast<size_t>(g)]) * g_inv_sd[static_cast<size_t>(g)];
            u[2 * kDim + g] = std::clamp(std::isfinite(v) ? v : 0.0f, -6.0f, 6.0f);
        }
        const float* H1 = w.data() + lay.off_h1;
        const float* hb1 = w.data() + lay.off_hb1;
        for (int k = 0; k < kHid; ++k) sc.q_pre[static_cast<size_t>(k)] = hb1[k];
        for (int m = 0; m < lay.head_in; ++m) {
            const float um = u[m];
            const float* row = H1 + static_cast<size_t>(m) * kHid;
            for (int k = 0; k < kHid; ++k) sc.q_pre[static_cast<size_t>(k)] += um * row[k];
        }
        const float* h2 = w.data() + lay.off_h2;
        float out = w[lay.off_hb2];
        for (int k = 0; k < kHid; ++k) {
            const float a = sc.q_pre[static_cast<size_t>(k)] > 0.0f ? sc.q_pre[static_cast<size_t>(k)] : 0.0f;
            sc.q_act[static_cast<size_t>(k)] = a;
            out += a * h2[k];
        }
        return out;
    }

    // Adds gradient of dL/dout (scalar `g_out`) for this peptide into `grad` (size lay.total).
    void backward_one(const uint8_t* tok, int L, float g_out, Scratch& sc, float* grad, const float* wt_all = nullptr) const noexcept {
        std::array<float, kDepth * kKernel * kDim * kDim> local_wt;
        const float* wt_ptr = wt_all;
        if (wt_ptr == nullptr) {
            for (int l = 0; l < kDepth; ++l)
                transpose_conv_w(w.data() + lay.off_w[static_cast<size_t>(l)], local_wt.data() + l * kKernel * kDim * kDim);
            wt_ptr = local_wt.data();
        }
        grad[lay.off_hb2] += g_out;
        const float* h2 = w.data() + lay.off_h2;
        float* gh2 = grad + lay.off_h2;
        float* ghb1 = grad + lay.off_hb1;
        std::array<float, kHid> dq{};
        for (int k = 0; k < kHid; ++k) {
            gh2[k] += g_out * sc.q_act[static_cast<size_t>(k)];
            const float g = sc.q_pre[static_cast<size_t>(k)] > 0.0f ? g_out * h2[k] : 0.0f;
            dq[static_cast<size_t>(k)] = g;
            ghb1[k] += g;
        }
        const float* H1 = w.data() + lay.off_h1;
        float* gH1 = grad + lay.off_h1;
        const float* u = sc.u.data();
        std::array<float, 2 * kDim> du{};
        for (int m = 0; m < lay.head_in; ++m) {
            const float um = u[m];
            float* grow = gH1 + static_cast<size_t>(m) * kHid;
            for (int k = 0; k < kHid; ++k) grow[k] += um * dq[static_cast<size_t>(k)];
            if (m < 2 * kDim) {
                const float* row = H1 + static_cast<size_t>(m) * kHid;
                float acc = 0.0f;
                for (int k = 0; k < kHid; ++k) acc += row[k] * dq[static_cast<size_t>(k)];
                du[static_cast<size_t>(m)] = acc;
            }
        }
        float* d_cur = sc.d_cur.data();
        for (int t = 0; t < L; ++t) {
            float* dst = d_cur + t * kDim;
            for (int j = 0; j < kDim; ++j) dst[j] = du[static_cast<size_t>(j)] * 0.1f;
        }
        for (int j = 0; j < kDim; ++j) {
            if (L > 0) d_cur[sc.argmax[static_cast<size_t>(j)] * kDim + j] += du[static_cast<size_t>(kDim + j)];
        }
        for (int l = kDepth - 1; l >= 0; --l) {
            conv_bwd(sc.h[l].data(), sc.pre[l].data(), wt_ptr + l * kKernel * kDim * kDim,
                     sc.d_cur.data(), sc.d_next.data(),
                     grad + lay.off_w[static_cast<size_t>(l)], grad + lay.off_b[static_cast<size_t>(l)],
                     sc.dz.data(), L);
            sc.d_cur.swap(sc.d_next);
        }
        float* gE_aa = grad + lay.off_aa;
        float* gE_fr = grad + lay.off_front;
        float* gE_bk = grad + lay.off_back;
        const float* dh0 = sc.d_cur.data();
        for (int t = 0; t < L; ++t) {
            const uint8_t tk = tok[t] < kTokens ? tok[t] : 0;
            const int pf = std::min(t, kPos - 1);
            const int pb = std::min(L - 1 - t, kPos - 1);
            const float* src = dh0 + t * kDim;
            if (tk > 0) {
                float* ga = gE_aa + tk * kDim;
                for (int j = 0; j < kDim; ++j) ga[j] += src[j];
            }
            float* gf = gE_fr + pf * kDim;
            float* gb = gE_bk + pb * kDim;
            for (int j = 0; j < kDim; ++j) { gf[j] += src[j]; gb[j] += src[j]; }
        }
    }

    // Computes the 2*kDim (128-float) pooled conv trunk for one sequence into `trunk_out` (size 2*kDim).
    void forward_trunk(const uint8_t* tok, int L, Scratch& sc, float* trunk_out) const noexcept {
        sc.ensure(L, lay.head_in);
        const float* E_aa = w.data() + lay.off_aa;
        const float* E_fr = w.data() + lay.off_front;
        const float* E_bk = w.data() + lay.off_back;
        float* h0 = sc.h[0].data();
        for (int t = 0; t < L; ++t) {
            const uint8_t tk = tok[t] < kTokens ? tok[t] : 0;
            const int pf = std::min(t, kPos - 1);
            const int pb = std::min(L - 1 - t, kPos - 1);
            const float* ea = E_aa + tk * kDim;
            const float* ef = E_fr + pf * kDim;
            const float* eb = E_bk + pb * kDim;
            float* dst = h0 + t * kDim;
            if (tk == 0) {
                for (int j = 0; j < kDim; ++j) dst[j] = ef[j] + eb[j];
            } else {
                for (int j = 0; j < kDim; ++j) dst[j] = ea[j] + ef[j] + eb[j];
            }
        }
        for (int l = 0; l < kDepth; ++l) {
            conv_fwd(sc.h[l].data(), w.data() + lay.off_w[static_cast<size_t>(l)],
                     w.data() + lay.off_b[static_cast<size_t>(l)], sc.pre[l].data(), sc.h[l + 1].data(), L);
        }
        const float* hl = sc.h[kDepth].data();
        for (int j = 0; j < kDim; ++j) {
            float sum = 0.0f;
            float mx = -std::numeric_limits<float>::infinity();
            for (int t = 0; t < L; ++t) {
                const float v = hl[t * kDim + j];
                sum += v;
                if (v > mx) mx = v;
            }
            trunk_out[j] = sum * 0.1f;
            trunk_out[kDim + j] = L > 0 ? mx : 0.0f;
        }
    }

    float forward_head(const float* trunk_u, const float* g_raw) const noexcept {
        std::array<float, kHid> qp{};
        const float* H1 = w.data() + lay.off_h1;
        const float* hb1 = w.data() + lay.off_hb1;
        for (int k = 0; k < kHid; ++k) qp[static_cast<size_t>(k)] = hb1[k];
        for (int m = 0; m < 2 * kDim; ++m) {
            const float um = trunk_u[m];
            const float* row = H1 + static_cast<size_t>(m) * kHid;
            for (int k = 0; k < kHid; ++k) qp[static_cast<size_t>(k)] += um * row[k];
        }
        for (int g = 0; g < lay.n_global; ++g) {
            const float v = (g_raw[g] - g_mu[static_cast<size_t>(g)]) * g_inv_sd[static_cast<size_t>(g)];
            const float um = std::clamp(std::isfinite(v) ? v : 0.0f, -6.0f, 6.0f);
            const float* row = H1 + static_cast<size_t>(2 * kDim + g) * kHid;
            for (int k = 0; k < kHid; ++k) qp[static_cast<size_t>(k)] += um * row[k];
        }
        const float* h2 = w.data() + lay.off_h2;
        float out = w[lay.off_hb2];
        for (int k = 0; k < kHid; ++k) {
            const float a = qp[static_cast<size_t>(k)] > 0.0f ? qp[static_cast<size_t>(k)] : 0.0f;
            out += a * h2[k];
        }
        return out;
    }

    std::vector<double> predict_indexed(const TokenBank& uniq_bank, const int64_t* inverse, size_t n_rows,
                                        const float* global_feats, const double* start, int n_threads) const {
        std::vector<double> out(n_rows);
        if (!valid || n_rows == 0) {
            for (size_t i = 0; i < n_rows; ++i) out[i] = start[i];
            return out;
        }
        const size_t n_u = uniq_bank.hash.size();
        std::vector<float> trunks(n_u * static_cast<size_t>(2 * kDim), 0.0f);
        [[maybe_unused]] const int nt = std::max(1, n_threads);
#ifdef _OPENMP
        #pragma omp parallel num_threads(nt)
#endif
        {
            Scratch sc;
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int64_t u = 0; u < static_cast<int64_t>(n_u); ++u) {
                const int32_t a = uniq_bank.off[static_cast<size_t>(u)];
                const int L = uniq_bank.off[static_cast<size_t>(u) + 1] - a;
                forward_trunk(uniq_bank.tok.data() + a, L, sc, trunks.data() + static_cast<size_t>(u) * (2 * kDim));
            }
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(n_rows); ++i) {
                const size_t u = static_cast<size_t>(inverse[i]);
                const float r = forward_head(trunks.data() + u * (2 * kDim), global_feats + static_cast<size_t>(i) * lay.n_global);
                out[static_cast<size_t>(i)] = start[i] + static_cast<double>(r) * y_scale;
            }
        }
        return out;
    }

    std::vector<double> predict(const TokenBank& bank, const float* global_feats, const double* start, int n_threads) const {
        const size_t n = bank.hash.size();
        std::vector<double> out(n);
        if (!valid) {
            for (size_t i = 0; i < n; ++i) out[i] = start[i];
            return out;
        }
        [[maybe_unused]] const int nt = std::max(1, n_threads);
#ifdef _OPENMP
        #pragma omp parallel num_threads(nt)
#endif
        {
            Scratch sc;
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
                const int32_t a = bank.off[static_cast<size_t>(i)];
                const int L = bank.off[static_cast<size_t>(i) + 1] - a;
                const float r = forward_one(bank.tok.data() + a, L, global_feats + i * lay.n_global, sc);
                out[static_cast<size_t>(i)] = start[i] + static_cast<double>(r) * y_scale;
            }
        }
        return out;
    }
};

inline double smooth_l1(double err, double beta) noexcept {
    const double a = std::abs(err);
    return a < beta ? (0.5 * a * a / beta) : (a - 0.5 * beta);
}

inline float smooth_l1_grad(double err, double beta) noexcept {
    if (err >= beta) return 1.0f;
    if (err <= -beta) return -1.0f;
    return static_cast<float>(err / beta);
}

inline void init_weights(RtConvModel& m, uint64_t seed) {
    m.w.assign(m.lay.total, 0.0f);
    uint64_t s = seed;
    auto u01 = [&]() -> double {
        s = mix64(s);
        return static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
    };
    auto normal = [&](float sd) -> float {
        const double u1 = std::max(1e-12, u01());
        const double u2 = u01();
        return static_cast<float>(sd * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2));
    };
    auto uniform = [&](float lim) -> float {
        return static_cast<float>((2.0 * u01() - 1.0) * lim);
    };
    for (size_t i = kDim; i < kTokens * kDim; ++i) m.w[m.lay.off_aa + i] = normal(0.3f);
    for (size_t i = 0; i < kPos * kDim; ++i) m.w[m.lay.off_front + i] = normal(0.3f);
    for (size_t i = 0; i < kPos * kDim; ++i) m.w[m.lay.off_back + i] = normal(0.3f);
    const float w_lim = 1.0f / std::sqrt(static_cast<float>(kKernel * kDim));
    for (int l = 0; l < kDepth; ++l) {
        for (size_t i = 0; i < kKernel * kDim * kDim; ++i) m.w[m.lay.off_w[static_cast<size_t>(l)] + i] = uniform(w_lim);
        for (size_t i = 0; i < kDim; ++i) m.w[m.lay.off_b[static_cast<size_t>(l)] + i] = uniform(w_lim);
    }
    const float h1_lim = 1.0f / std::sqrt(static_cast<float>(m.lay.head_in));
    for (size_t i = 0; i < static_cast<size_t>(m.lay.head_in) * kHid; ++i) m.w[m.lay.off_h1 + i] = uniform(h1_lim);
    for (size_t i = 0; i < kHid; ++i) m.w[m.lay.off_hb1 + i] = uniform(h1_lim);
    const float h2_lim = 1.0f / std::sqrt(static_cast<float>(kHid));
    for (size_t i = 0; i < kHid; ++i) m.w[m.lay.off_h2 + i] = uniform(h2_lim);
    m.w[m.lay.off_hb2] = 0.0f;
}

inline RtConvModel fit_rt_conv(const TokenBank& bank, const float* global_feats, int n_global,
                               const double* target, const double* start, const uint8_t* held,
                               int max_epochs, int n_threads) {
    RtConvModel m;
    m.lay = Layout(n_global);
    const size_t n = bank.hash.size();
    std::vector<int32_t> tr, va;
    tr.reserve(n); va.reserve(n / 4);
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(target[i]) || !std::isfinite(start[i])) continue;
        if (held[i] != 0) va.push_back(static_cast<int32_t>(i));
        else tr.push_back(static_cast<int32_t>(i));
    }
    if (tr.size() < 256 || va.size() < 32) return m;

    // Canonical order of training rows -> 100% invariant to input row order.
    auto canon_less = [&](int32_t a, int32_t b) {
        if (bank.hash[static_cast<size_t>(a)] != bank.hash[static_cast<size_t>(b)])
            return bank.hash[static_cast<size_t>(a)] < bank.hash[static_cast<size_t>(b)];
        const int la = bank.off[static_cast<size_t>(a) + 1] - bank.off[static_cast<size_t>(a)];
        const int lb = bank.off[static_cast<size_t>(b) + 1] - bank.off[static_cast<size_t>(b)];
        if (la != lb) return la < lb;
        const int cmp = (la > 0)
            ? std::memcmp(bank.tok.data() + bank.off[static_cast<size_t>(a)],
                          bank.tok.data() + bank.off[static_cast<size_t>(b)], static_cast<size_t>(la))
            : 0;
        if (cmp != 0) return cmp < 0;
        if (target[a] != target[b]) return target[a] < target[b];
        if (start[a] != start[b]) return start[a] < start[b];
        const float* ga = global_feats + static_cast<size_t>(a) * n_global;
        const float* gb = global_feats + static_cast<size_t>(b) * n_global;
        for (int g = 0; g < n_global; ++g) {
            const float va_g = std::isfinite(ga[g]) ? ga[g] : -1e38f;
            const float vb_g = std::isfinite(gb[g]) ? gb[g] : -1e38f;
            if (va_g != vb_g) return va_g < vb_g;
        }
        return false;
    };
    std::sort(tr.begin(), tr.end(), canon_less);
    std::sort(va.begin(), va.end(), canon_less);

    // Robust residual scale (MAD, falling back to SD) & feature standardization on training rows only.
    std::vector<double> res_tr(tr.size());
    for (size_t k = 0; k < tr.size(); ++k) res_tr[k] = target[tr[k]] - start[tr[k]];
    std::vector<double> tmp = res_tr;
    const size_t mid = tmp.size() / 2;
    std::nth_element(tmp.begin(), tmp.begin() + mid, tmp.end());
    const double med = tmp[mid];
    for (double& v : tmp) v = std::abs(v - med);
    std::nth_element(tmp.begin(), tmp.begin() + mid, tmp.end());
    const double mad = 1.4826 * tmp[mid];
    double s2 = 0.0;
    for (double v : res_tr) s2 += (v - med) * (v - med);
    const double sd = std::sqrt(s2 / static_cast<double>(tr.size()));
    m.y_scale = std::max(1e-6, mad > 1e-6 ? mad : std::max(1e-6, sd));

    m.g_mu.assign(static_cast<size_t>(n_global), 0.0f);
    m.g_inv_sd.assign(static_cast<size_t>(n_global), 1.0f);
    for (int g = 0; g < n_global; ++g) {
        double sum = 0.0, sq = 0.0;
        for (int32_t i : tr) {
            const float vf = global_feats[static_cast<size_t>(i) * n_global + g];
            const double v = std::isfinite(vf) ? static_cast<double>(vf) : 0.0;
            sum += v; sq += v * v;
        }
        const double mu = sum / static_cast<double>(tr.size());
        const double var = std::max(0.0, sq / static_cast<double>(tr.size()) - mu * mu);
        m.g_mu[static_cast<size_t>(g)] = static_cast<float>(mu);
        m.g_inv_sd[static_cast<size_t>(g)] = static_cast<float>(1.0 / (std::sqrt(var) + 1e-6));
    }

    constexpr double kBeta = 0.05;
    std::vector<double> y_norm(n, 0.0);
    for (int32_t i : tr) y_norm[static_cast<size_t>(i)] = (target[i] - start[i]) / m.y_scale;
    for (int32_t i : va) y_norm[static_cast<size_t>(i)] = (target[i] - start[i]) / m.y_scale;

    double loss0 = 0.0;
    for (int32_t i : va) loss0 += smooth_l1(-y_norm[static_cast<size_t>(i)], kBeta);
    loss0 /= static_cast<double>(va.size());
    m.loss_start = loss0;
    m.loss_best = loss0;

    init_weights(m, 0xC0FFEE123456789BULL);
    const size_t P = m.lay.total;
    std::vector<float> best_w;
    std::vector<float> adam_m(P, 0.0f), adam_v(P, 0.0f), grad(P, 0.0f);
    std::vector<std::vector<float>> chunk_grad(kChunks, std::vector<float>(P, 0.0f));
    std::vector<Scratch> chunk_sc(kChunks);

    // Weight-decay mask: decay conv/linear weights, not biases or embeddings? AdamW decays all (same as PyTorch AdamW).
    [[maybe_unused]] const int nt = std::max(1, n_threads);
    const int cap_ep = std::max(1, max_epochs);
    double lr = 2e-3;
    constexpr double kWd = 1e-4, kB1 = 0.9, kB2 = 0.999, kEps = 1e-8;
    int step = 0, stale = 0, halves = 0;

    std::vector<size_t> order(tr.size());
    for (size_t k = 0; k < tr.size(); ++k) order[k] = k;

    auto eval_val = [&]() -> double {
        std::vector<double> v_losses(va.size(), 0.0);
#ifdef _OPENMP
        #pragma omp parallel num_threads(nt)
#endif
        {
            Scratch sc;
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int64_t idx = 0; idx < static_cast<int64_t>(va.size()); ++idx) {
                const int32_t i = va[static_cast<size_t>(idx)];
                const int32_t a = bank.off[static_cast<size_t>(i)];
                const int L = bank.off[static_cast<size_t>(i) + 1] - a;
                const float pr = m.forward_one(bank.tok.data() + a, L, global_feats + static_cast<size_t>(i) * n_global, sc);
                v_losses[static_cast<size_t>(idx)] = smooth_l1(static_cast<double>(pr) - y_norm[static_cast<size_t>(i)], kBeta);
            }
        }
        double tot = 0.0;
        for (double v : v_losses) tot += v;
        return tot / static_cast<double>(va.size());
    };

    for (int ep = 0; ep < cap_ep; ++ep) {
        const uint64_t salt = mix64(static_cast<uint64_t>(ep + 1) * 0xD6E8FEB86659FD93ULL);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const uint64_t ha = mix64(bank.hash[static_cast<size_t>(tr[a])] ^ salt ^ static_cast<uint64_t>(a));
            const uint64_t hb = mix64(bank.hash[static_cast<size_t>(tr[b])] ^ salt ^ static_cast<uint64_t>(b));
            return ha != hb ? ha < hb : a < b;
        });
        const size_t n_batches = tr.size() / kBatch;
        std::vector<float> wt_batch(kDepth * kKernel * kDim * kDim, 0.0f);
        for (size_t b_i = 0; b_i < n_batches; ++b_i) {
            for (int l = 0; l < kDepth; ++l)
                transpose_conv_w(m.w.data() + m.lay.off_w[static_cast<size_t>(l)], wt_batch.data() + l * kKernel * kDim * kDim);
            const size_t base = b_i * kBatch;
            const double cur_lr = (ep == 0 && n_batches > 1) ? lr * (0.25 + 0.75 * static_cast<double>(b_i + 1) / static_cast<double>(n_batches)) : lr;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nt)
#endif
            for (int c = 0; c < kChunks; ++c) {
                float* cg = chunk_grad[static_cast<size_t>(c)].data();
                std::memset(cg, 0, P * sizeof(float));
                Scratch& sc = chunk_sc[static_cast<size_t>(c)];
                const size_t lo = base + static_cast<size_t>(c) * (kBatch / kChunks);
                const size_t hi = base + static_cast<size_t>(c + 1) * (kBatch / kChunks);
                for (size_t u = lo; u < hi; ++u) {
                    const int32_t i = tr[order[u]];
                    const int32_t a = bank.off[static_cast<size_t>(i)];
                    const int L = bank.off[static_cast<size_t>(i) + 1] - a;
                    const float pr = m.forward_one(bank.tok.data() + a, L, global_feats + static_cast<size_t>(i) * n_global, sc);
                    const float g = smooth_l1_grad(static_cast<double>(pr) - y_norm[static_cast<size_t>(i)], kBeta) * (1.0f / static_cast<float>(kBatch));
                    m.backward_one(bank.tok.data() + a, L, g, sc, cg, wt_batch.data());
                }
            }
            // Deterministic fixed-order reduction across the 16 chunks -> bit-identical 1t == Nt.
            double gnorm2 = 0.0;
            for (size_t p = 0; p < P; ++p) {
                double acc = 0.0;
                for (int c = 0; c < kChunks; ++c) acc += static_cast<double>(chunk_grad[static_cast<size_t>(c)][p]);
                grad[p] = static_cast<float>(acc);
                gnorm2 += acc * acc;
            }
            const float clip = gnorm2 > 1.0 ? static_cast<float>(1.0 / std::sqrt(gnorm2)) : 1.0f;
            ++step;
            const double bc1 = 1.0 - std::pow(kB1, step);
            const double bc2 = 1.0 - std::pow(kB2, step);
            const float step_size = static_cast<float>(cur_lr / bc1);
            const float inv_bc2 = static_cast<float>(1.0 / bc2);
            const float decay = static_cast<float>(1.0 - cur_lr * kWd);
            for (size_t p = 0; p < P; ++p) {
                const float g = grad[p] * clip;
                const float mp = static_cast<float>(kB1) * adam_m[p] + static_cast<float>(1.0 - kB1) * g;
                const float vp = static_cast<float>(kB2) * adam_v[p] + static_cast<float>(1.0 - kB2) * g * g;
                adam_m[p] = mp;
                adam_v[p] = vp;
                m.w[p] = m.w[p] * decay - step_size * mp / (std::sqrt(vp * inv_bc2) + static_cast<float>(kEps));
            }
            // Keep pad token embedding strictly zero.
            std::memset(m.w.data() + m.lay.off_aa, 0, kDim * sizeof(float));
        }
        const double vl = eval_val();
        m.epochs_trained = ep + 1;
        if (vl < m.loss_best - 1e-5 * m.loss_start) {
            m.loss_best = vl;
            best_w = m.w;
            stale = 0;
        } else {
            ++stale;
            if (stale >= 2) {
                lr *= 0.5;
                stale = 0;
                ++halves;
                if (halves >= 3) break;
            }
        }
    }
    if (!best_w.empty()) {
        m.w = std::move(best_w);
        m.valid = true;
    } else {
        m.w.clear();
        m.valid = false;
    }
    return m;
}

using ScalarSeqConvModel = RtConvModel;
} // namespace rt_net

// 100% BLAS/LAPACK-free, thread-count-invariant IEEE-754 double-precision linear algebra (-ffp-contract=off).
// Eliminates OpenBLAS/LAPACK SIMD-kernel and thread-tree reduction non-determinism across platforms.
namespace det_linalg {

inline void matvec_f64(const double* X, size_t n, size_t p, const double* w, double bias, double* out, int n_threads = 1) noexcept {
    [[maybe_unused]] const int nt = std::max(1, n_threads);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static) if (n >= 4096)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
        const double* row = X + static_cast<size_t>(i) * p;
        double acc = bias;
        for (size_t j = 0; j < p; ++j) acc += row[j] * w[j];
        out[static_cast<size_t>(i)] = acc;
    }
}

// Deterministic cyclic Jacobi eigensolver for real symmetric p x p matrix A (row-major).
inline void sym_eigh_jacobi(std::vector<double>& A, size_t p, std::vector<double>& evals, std::vector<double>& V) noexcept {
    V.assign(p * p, 0.0);
    evals.resize(p, 0.0);
    for (size_t i = 0; i < p; ++i) V[i * p + i] = 1.0;
    if (p == 0) return;
    double norm2 = 0.0;
    for (double v : A) norm2 += v * v;
    const double tol = 1e-15 * std::sqrt(std::max(1e-300, norm2));
    for (int sweep = 0; sweep < 80; ++sweep) {
        double max_off = 0.0;
        for (size_t r = 0; r < p; ++r)
            for (size_t c = r + 1; c < p; ++c)
                max_off = std::max(max_off, std::abs(A[r * p + c]));
        if (max_off <= tol) break;
        for (size_t r = 0; r < p; ++r) {
            for (size_t c = r + 1; c < p; ++c) {
                const double apq = A[r * p + c];
                if (std::abs(apq) <= tol) continue;
                const double app = A[r * p + r];
                const double aqq = A[c * p + c];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double cs = 1.0 / std::sqrt(1.0 + t * t);
                const double sn = t * cs;
                A[r * p + r] = app - t * apq;
                A[c * p + c] = aqq + t * apq;
                A[r * p + c] = 0.0;
                A[c * p + r] = 0.0;
                for (size_t k = 0; k < p; ++k) {
                    if (k == r || k == c) continue;
                    const double air = A[k * p + r];
                    const double aic = A[k * p + c];
                    const double nr = cs * air - sn * aic;
                    const double nc = sn * air + cs * aic;
                    A[k * p + r] = nr; A[r * p + k] = nr;
                    A[k * p + c] = nc; A[c * p + k] = nc;
                }
                for (size_t k = 0; k < p; ++k) {
                    const double vir = V[k * p + r];
                    const double vic = V[k * p + c];
                    V[k * p + r] = cs * vir - sn * vic;
                    V[k * p + c] = sn * vir + cs * vic;
                }
            }
        }
    }
    for (size_t i = 0; i < p; ++i) evals[i] = A[i * p + i];
}

inline std::vector<double> fit_ridge_gcv(const double* Z, size_t n, size_t p, const double* y, const double* weights) {
    std::vector<double> out(p, 0.0);
    if (n == 0 || p == 0) return out;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(y[i]) || (weights && !std::isfinite(weights[i])))
            throw std::invalid_argument("fit_ridge_gcv: y and weights must be finite");
        for (size_t j = 0; j < p; ++j)
            if (!std::isfinite(Z[i * p + j]))
                throw std::invalid_argument("fit_ridge_gcv: Z must be finite");
    }
    std::vector<double> G(p * p, 0.0), Zty(p, 0.0);
    double y_norm2 = 0.0, n_eff = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double w = weights ? std::max(0.0, weights[i]) : 1.0;
        n_eff += w;
        if (w <= 0.0) continue;
        const double* zr = Z + i * p;
        const double wy = w * y[i];
        y_norm2 += w * y[i] * y[i];
        for (size_t j = 0; j < p; ++j) {
            const double wzj = w * zr[j];
            Zty[j] += wy * zr[j];
            double* gr = G.data() + j * p;
            for (size_t k = j; k < p; ++k) gr[k] += wzj * zr[k];
        }
    }
    for (size_t j = 0; j < p; ++j)
        for (size_t k = 0; k < j; ++k) G[j * p + k] = G[k * p + j];

    std::vector<double> evals, V;
    sym_eigh_jacobi(G, p, evals, V);
    std::vector<double> s2(p, 0.0), Vty(p, 0.0), proj2(p, 0.0);
    double u_norm2 = 0.0;
    for (size_t k = 0; k < p; ++k) {
        s2[k] = std::max(0.0, evals[k]);
        double acc = 0.0;
        for (size_t j = 0; j < p; ++j) acc += V[j * p + k] * Zty[j];
        Vty[k] = acc;
        if (s2[k] > 1e-12) {
            proj2[k] = (acc * acc) / s2[k];
            u_norm2 += proj2[k];
        }
    }
    static constexpr double kLams[10] = {1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0};
    double best_lam = 100.0, best_gcv = std::numeric_limits<double>::infinity();
    for (double lam : kLams) {
        double rss_pen = 0.0, df = 0.0;
        for (size_t k = 0; k < p; ++k) {
            const double sh = lam / (s2[k] + lam);
            rss_pen += (sh * sh) * proj2[k];
            df += s2[k] / (s2[k] + lam);
        }
        const double rss = std::max(0.0, y_norm2 - u_norm2) + rss_pen;
        const double denom = std::max(1e-3, 1.0 - df / std::max(1.0, n_eff));
        const double gcv = rss / (denom * denom);
        if (gcv < best_gcv) {
            best_gcv = gcv;
            best_lam = lam;
        }
    }
    std::vector<double> coeff_eig(p, 0.0);
    for (size_t k = 0; k < p; ++k) coeff_eig[k] = Vty[k] / (s2[k] + best_lam);
    for (size_t j = 0; j < p; ++j) {
        double acc = 0.0;
        for (size_t k = 0; k < p; ++k) acc += V[j * p + k] * coeff_eig[k];
        out[j] = acc;
    }
    return out;
}

inline std::vector<double> solve_spd_jacobi(std::vector<double>& A, size_t p, const std::vector<double>& b, double reg_floor = 1e-12) {
    std::vector<double> evals, V;
    sym_eigh_jacobi(A, p, evals, V);
    std::vector<double> x(p, 0.0), vtb(p, 0.0);
    for (size_t k = 0; k < p; ++k) {
        double acc = 0.0;
        for (size_t j = 0; j < p; ++j) acc += V[j * p + k] * b[j];
        vtb[k] = acc / std::max(reg_floor, evals[k]);
    }
    for (size_t j = 0; j < p; ++j) {
        double acc = 0.0;
        for (size_t k = 0; k < p; ++k) acc += V[j * p + k] * vtb[k];
        x[j] = acc;
    }
    return x;
}

inline std::pair<std::vector<double>, double> fit_huber_ridge(const double* Z, size_t n, size_t p, const double* r, double lam, double sig) {
    std::vector<double> beta(p, 0.0);
    if (n == 0 || p == 0) return {beta, 0.0};
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(r[i]))
            throw std::invalid_argument("fit_huber_ridge: r must be finite");
        for (size_t j = 0; j < p; ++j)
            if (!std::isfinite(Z[i * p + j]))
                throw std::invalid_argument("fit_huber_ridge: Z must be finite");
    }
    const double thr = 1.5 * sig;
    std::vector<double> w(n, 1.0), zb(n, 0.0);
    for (size_t i = 0; i < n; ++i) w[i] = std::min(1.0, thr / std::max(std::abs(r[i]), 1e-6));
    double bias = 0.0;
    for (int it = 0; it < 3; ++it) {
        double ws = 0.0;
        for (double wi : w) ws += wi;
        ws = std::max(1e-12, ws);
        matvec_f64(Z, n, p, beta.data(), 0.0, zb.data(), 1);
        double b_num = 0.0;
        for (size_t i = 0; i < n; ++i) b_num += w[i] * (r[i] - zb[i]);
        bias = b_num / ws;
        std::vector<double> A(p * p, 0.0), rhs(p, 0.0);
        for (size_t j = 0; j < p; ++j) A[j * p + j] = lam;
        for (size_t i = 0; i < n; ++i) {
            const double wi = w[i];
            const double wrc = wi * (r[i] - bias);
            const double* zr = Z + i * p;
            for (size_t j = 0; j < p; ++j) {
                rhs[j] += zr[j] * wrc;
                const double wzj = wi * zr[j];
                double* ar = A.data() + j * p;
                for (size_t k = j; k < p; ++k) ar[k] += wzj * zr[k];
            }
        }
        for (size_t j = 0; j < p; ++j)
            for (size_t k = 0; k < j; ++k) A[j * p + k] = A[k * p + j];
        beta = solve_spd_jacobi(A, p, rhs, std::max(1e-12, 1e-9 * lam));
        matvec_f64(Z, n, p, beta.data(), 0.0, zb.data(), 1);
        for (size_t i = 0; i < n; ++i) {
            const double res = (r[i] - bias) - zb[i];
            w[i] = std::min(1.0, thr / std::max(std::abs(res), 1e-6));
        }
    }
    return {beta, bias};
}


inline std::tuple<double, double, double> fit_error_core(const double* err_in, size_t n_in, double window) {
    if (!(std::isfinite(window) && window > 0.0))
        throw std::invalid_argument("fit_error_core: window must be finite and positive");
    std::vector<double> e;
    e.reserve(n_in);
    for (size_t i = 0; i < n_in; ++i)
        if (std::isfinite(err_in[i])) e.push_back(err_in[i]);
    if (e.size() < 20) return {0.0, window / 3.0, 1.0};
    std::sort(e.begin(), e.end());
    const size_t n = e.size();
    const size_t k = std::max<size_t>(5, n / 10);
    size_t best_j = 0;
    double best_gap = e[k] - e[0];
    for (size_t j = 1; j + k < n; ++j) {
        const double g = e[j + k] - e[j];
        if (g < best_gap) { best_gap = g; best_j = j; }
    }
    double centre = 0.5 * (e[best_j] + e[best_j + k]);
    double spread = std::max(best_gap * 4.0, 1e-3 * window);
    double chance = 0.5;
    constexpr double kInvSqrt2Pi = 0.39894228040143267794;
    std::vector<double> w(n, 0.0);
    for (int it = 0; it < 200; ++it) {
        const double inv_s = 1.0 / spread;
        const double norm_c = (1.0 - chance) * kInvSqrt2Pi * inv_s;
        const double bg = chance / (2.0 * window);
        double total = 0.0, we_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double z = (e[i] - centre) * inv_s;
            const double core = norm_c * std::exp(-0.5 * z * z);
            const double wi = core / std::max(1e-300, core + bg);
            w[i] = wi;
            total += wi;
            we_sum += wi * e[i];
        }
        const double prev_centre = centre;
        const double prev_spread = spread;
        const double prev_chance = chance;
        if (!(total > 1e-300)) {
            spread = std::max(spread, 1e-3 * window);
            chance = 1.0 - 1e-6;
            break;
        }
        centre = we_sum / total;
        double var_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double d = e[i] - centre;
            var_sum += w[i] * d * d;
        }
        spread = std::max(std::sqrt(var_sum / total), 1e-3 * window);
        chance = std::clamp(1.0 - total / static_cast<double>(n), 1e-6, 1.0 - 1e-6);
        if (std::abs(spread - prev_spread) <= 1e-6 * spread
            && std::abs(centre - prev_centre) <= 1e-6 * spread
            && std::abs(chance - prev_chance) <= 1e-6) break;
    }
    return {centre, spread, chance};
}

// Exact O(n) weighted Pool-Adjacent-Violators Algorithm (PAVA) for monotone non-increasing regression.
inline std::vector<double> weighted_pava_nonincreasing(const double* vals, const double* weights, size_t n) {
    std::vector<double> out(n, 0.0);
    if (n == 0) return out;
    std::vector<double> v(n, 0.0), w(n, 0.0);
    std::vector<size_t> cnt(n, 0);
    size_t top = 0;
    for (size_t i = 0; i < n; ++i) {
        v[top] = vals[i];
        w[top] = weights[i];
        cnt[top] = 1;
        while (top > 0 && v[top - 1] < v[top]) {
            const double tw = w[top - 1] + w[top];
            v[top - 1] = (tw > 1e-300) ? ((v[top - 1] * w[top - 1] + v[top] * w[top]) / tw) : 0.5 * (v[top - 1] + v[top]);
            w[top - 1] = tw;
            cnt[top - 1] += cnt[top];
            --top;
        }
        ++top;
    }
    size_t pos = 0;
    for (size_t b = 0; b < top; ++b) {
        for (size_t k = 0; k < cnt[b]; ++k) out[pos++] = v[b];
    }
    return out;
}

// Finite-variance boundary Student-t(nu=2) IQR-matched two-sided (1 - alpha) quantile (exact algebraic CDF q / sqrt(2 + q^2)).
inline double student_t2_iqr_prior_tol(double sig_mad, double alpha) noexcept {
    const double a = std::clamp(alpha, 1e-6, 0.25);
    const double q75_t2 = std::sqrt(2.0 / 3.0);
    const double q_a_t2 = std::sqrt(2.0 * (1.0 - a) * (1.0 - a) / std::max(1e-12, a * (2.0 - a)));
    return sig_mad * (0.6744897501960817 / q75_t2) * q_a_t2;
}

// Zero-parameter Grenander-PAVA monotone target-vs-decoy precursor survival (1 - alpha) tolerance.
// Immune to Orbitrap central cuspiness, TripleTOF TDC clock-tick flat tops, and isolated far-tail PTM bumps.
inline double grenander_precursor_tol(
    const double* abs_err, const uint8_t* is_target, size_t n, double pre_sig, int m_decoys, double alpha
) {
    const double a = std::clamp(alpha, 1e-6, 0.25);
    const double tau_prior = student_t2_iqr_prior_tol(pre_sig, a);
    if (n < 20) return tau_prior;
    const double mf = static_cast<double>(std::max(1, m_decoys));
    std::vector<std::pair<double, uint8_t>> items;
    items.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (std::isfinite(abs_err[i]) && abs_err[i] >= 0.0) {
            // Conservative tie-break at identical |ppm|: decoys (0) ordered before targets (1)
            items.emplace_back(abs_err[i], is_target[i] ? uint8_t(1) : uint8_t(0));
        }
    }
    const size_t nv = items.size();
    if (nv < 20) return tau_prior;
    std::sort(items.begin(), items.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first < rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
    });
    std::vector<double> y(nv, 0.0), ones(nv, 1.0);
    for (size_t i = 0; i < nv; ++i) y[i] = static_cast<double>(items[i].second);
    const std::vector<double> p_hat = weighted_pava_nonincreasing(y.data(), ones.data(), nv);
    std::vector<double> s_hat(nv, 0.0);
    double tot_sig = 0.0;
    for (size_t i = 0; i < nv; ++i) {
        const double si = std::max(0.0, ((mf + 1.0) * p_hat[i] - 1.0) / mf);
        s_hat[i] = si;
        tot_sig += si;
    }
    if (!(tot_sig > 0.0)) return tau_prior;
    const double target_mass = (1.0 - a) * tot_sig;
    double cum = 0.0, q_emp = items.back().first;
    for (size_t i = 0; i < nv; ++i) {
        const double prev = cum;
        cum += s_hat[i];
        if (cum >= target_mass) {
            const double r_hi = items[i].first;
            const double r_lo = (i > 0) ? items[i - 1].first : 0.0;
            const double frac = (s_hat[i] > 1e-12) ? std::clamp((target_mass - prev) / s_hat[i], 0.0, 1.0) : 1.0;
            q_emp = r_lo + frac * (r_hi - r_lo);
            break;
        }
    }
    const double n_tail = a * tot_sig;
    const double w_emp = n_tail / (n_tail + 1.0);
    return w_emp * q_emp + (1.0 - w_emp) * tau_prior;
}

// Zero-parameter unbinned Grenander (1956) monotone non-increasing fragment-error survival (1 - alpha) tolerance.
inline double grenander_fragment_tol(
    const double* abs_err, size_t n, double window, double n_queried_slots, double ms2_sig, double lambda_ppm, double alpha
) {
    const double a = std::clamp(alpha, 1e-6, 0.25);
    const double tau_prior = student_t2_iqr_prior_tol(ms2_sig, a);
    if (n < 20 || !(window > 0.0)) return tau_prior;
    std::vector<double> r;
    r.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (std::isfinite(abs_err[i])) {
            const double av = std::abs(abs_err[i]);
            if (av <= window) r.push_back(av);
        }
    }
    if (r.size() < 20) return tau_prior;
    std::sort(r.begin(), r.end());
    const double w_box = std::max(window, r.back() + 1e-6);
    std::vector<double> edges;
    std::vector<double> counts;
    edges.reserve(r.size() + 2);
    counts.reserve(r.size() + 1);
    edges.push_back(0.0);
    size_t i = 0;
    const size_t nr = r.size();
    while (i < nr) {
        const double r_cur = std::max(edges.back() + 1e-4, r[i]);
        if (r_cur > w_box) {
            if (!counts.empty()) counts.back() += static_cast<double>(nr - i);
            break;
        }
        size_t j = i + 1;
        while (j < nr && r[j] <= r_cur + 1e-4) ++j;
        edges.push_back(r_cur);
        counts.push_back(static_cast<double>(j - i));
        i = j;
    }
    if (w_box > edges.back() + 1e-4) {
        edges.push_back(w_box);
        counts.push_back(0.0);
    }
    const size_t nb = counts.size();
    if (nb == 0) return tau_prior;
    std::vector<double> widths(nb, 0.0), raw_dens(nb, 0.0);
    for (size_t b = 0; b < nb; ++b) {
        widths[b] = 2.0 * (edges[b + 1] - edges[b]);
        raw_dens[b] = counts[b] / std::max(1e-12, widths[b]);
    }
    const std::vector<double> gren_dens = weighted_pava_nonincreasing(raw_dens.data(), widths.data(), nb);
    const double q_slots = std::max(static_cast<double>(nr), n_queried_slots);
    const double bg_rate = std::max(gren_dens.back(), q_slots * std::max(0.0, lambda_ppm));
    std::vector<double> sig_mass(nb, 0.0);
    double tot_sig = 0.0;
    for (size_t b = 0; b < nb; ++b) {
        sig_mass[b] = std::max(0.0, gren_dens[b] - bg_rate) * widths[b];
        tot_sig += sig_mass[b];
    }
    if (!(tot_sig > 0.0)) return tau_prior;
    const double target_mass = (1.0 - a) * tot_sig;
    double cum = 0.0, q_emp = edges.back();
    for (size_t b = 0; b < nb; ++b) {
        const double prev = cum;
        cum += sig_mass[b];
        if (cum >= target_mass) {
            const double frac = (sig_mass[b] > 1e-12) ? std::clamp((target_mass - prev) / sig_mass[b], 0.0, 1.0) : 1.0;
            q_emp = edges[b] + frac * (edges[b + 1] - edges[b]);
            break;
        }
    }
    const double n_tail = a * tot_sig;
    const double w_emp = n_tail / (n_tail + 1.0);
    return w_emp * q_emp + (1.0 - w_emp) * tau_prior;
}

} // namespace det_linalg
} // namespace cupella

#pragma once
// Small 1D convolutional network that learns retention-time residuals directly from peptide sequences on one run.
//
// Architecture: residue + terminal-position embeddings (32 ch) -> 3 residual 1D convolutions (kernel 5, ReLU, no norm)
// -> sum/10 and max pooling concatenated with standardized global features -> hidden layer (128, ReLU) -> scalar residual.
// Trained with smooth-L1 loss (beta = 0.05 in residual SD units) and AdamW over one cycle of the step size; the pass that is
// best on held-out peptide families is kept.
// Batch gradients reduce across 16 fixed deterministic chunks, so 1 thread and N threads produce bit-identical weights.
#include "one_cycle.hpp"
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

constexpr int kDim = 32;
constexpr int kKernel = 5;
constexpr int kHalf = kKernel / 2;
constexpr int kDepth = 3;
constexpr int kTokens = 25;         // 0=pad, 1..20=AA, 21=M(ox), 22=pS, 23=pT, 24=pY
constexpr int kPos = 10;            // distance from N- and C-terminus, clamped to 0..9
constexpr int kHid = 128;
constexpr int kBatch = 128;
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

// The layout of the optimiser and of all gradients: in the convolutions and in the hidden layer, all weights into one
// output lie next to each other (`to_columns`), everything else is as in the model. The backward pass visits outputs, and
// about half of them are switched off, so that whole rows can be left out.
inline void to_columns(const float* __restrict W, float* __restrict T, int inputs, int outputs) noexcept {
    for (int i0 = 0; i0 < inputs; i0 += 16)
        for (int j = 0; j < outputs; ++j)
            for (int i = i0; i < std::min(inputs, i0 + 16); ++i) T[j * inputs + i] = W[i * outputs + j];
}

// Backward through residual conv + ReLU: given d_out[L][D] and WT[k][j][i] = W[k][i][j], accumulates dWT, db and writes d_in[L][D].
CUPELLA_RT_CLONES inline void conv_bwd(const float* __restrict in, const float* __restrict pre, const float* __restrict WT,
                                       const float* __restrict d_out, float* __restrict d_in,
                                       float* __restrict dWT, float* __restrict db, float* __restrict dz_buf, int L) noexcept {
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
        for (int t = std::max(0, kHalf - k); t < std::min(L, L + kHalf - k); ++t) {
            const float* x = in + (t + k - kHalf) * kDim;
            const float* dz = dz_buf + t * kDim;
            for (int j = 0; j < kDim; ++j) {
                const float g = dz[j];
                if (g == 0.0f) continue;
                float* row = dWT + (k * kDim + j) * kDim;
                for (int i = 0; i < kDim; ++i) row[i] += g * x[i];
            }
        }
    }
    // d_in[t+k-2][i] += sum_{k, j} WT[k][j][i] * dz[t][j], for every place in the order of k, four outputs at a time
    for (int t = L - 1; t >= 0; --t) {
        const float* dz = dz_buf + t * kDim;
        const int k0 = std::max(0, kHalf - t), k1 = std::min(kKernel, L - t + kHalf);
        for (int j = 0; j < kDim; j += 4) {
            int row[4], n = 0;
            for (int q = j; q < j + 4; ++q) if (dz[q] != 0.0f) row[n++] = q;
            if (n == 0) continue;
            const float g0 = dz[row[0]], g1 = n > 1 ? dz[row[1]] : 0.0f, g2 = n > 2 ? dz[row[2]] : 0.0f, g3 = n > 3 ? dz[row[3]] : 0.0f;
            for (int k = k0; k < k1; ++k) {
                float* gi = d_in + (t + k - kHalf) * kDim;
                const float* w = WT + k * kDim * kDim;
                const float *r0 = w + row[0] * kDim, *r1 = w + row[n > 1 ? 1 : 0] * kDim, *r2 = w + row[n > 2 ? 2 : 0] * kDim, *r3 = w + row[n > 3 ? 3 : 0] * kDim;
                if (n == 1) for (int i = 0; i < kDim; ++i) gi[i] += g0 * r0[i];
                else if (n == 2) for (int i = 0; i < kDim; ++i) gi[i] += g0 * r0[i] + g1 * r1[i];
                else if (n == 3) for (int i = 0; i < kDim; ++i) gi[i] += g0 * r0[i] + g1 * r1[i] + g2 * r2[i];
                else for (int i = 0; i < kDim; ++i) gi[i] += g0 * r0[i] + g1 * r1[i] + g2 * r2[i] + g3 * r3[i];
            }
        }
    }
}

// Sum and maximum over the residues, and where the maximum lies.
CUPELLA_RT_CLONES inline void pool(const float* __restrict h, int L, float* __restrict sum, float* __restrict top, int* __restrict at) noexcept {
    for (int j = 0; j < kDim; ++j) { sum[j] = 0.0f; top[j] = -std::numeric_limits<float>::infinity(); at[j] = 0; }
    for (int t = 0; t < L; ++t) {
        const float* v = h + t * kDim;
        for (int j = 0; j < kDim; ++j) {
            sum[j] += v[j];
            at[j] = v[j] > top[j] ? t : at[j];
            top[j] = v[j] > top[j] ? v[j] : top[j];
        }
    }
    for (int j = 0; j < kDim; ++j) { sum[j] *= 0.1f; top[j] = L > 0 ? top[j] : 0.0f; }
}

// q[k] += sum_m u[m] * W[m][k], in the order of m
CUPELLA_RT_CLONES inline void add_hidden(const float* __restrict u, const float* __restrict W, int n, float* __restrict q) noexcept {
    for (int m = 0; m < n; ++m) {
        const float um = u[m];
        const float* row = W + static_cast<size_t>(m) * kHid;
        for (int k = 0; k < kHid; ++k) q[k] += um * row[k];
    }
}

// Backward through the hidden layer: gradient of its weights and of the pooled inputs.
CUPELLA_RT_CLONES inline void hidden_bwd(const float* __restrict dq, const float* __restrict u, const float* __restrict WT, int n,
                                         float* __restrict dWT, float* __restrict du) noexcept {
    for (int k = 0; k < kHid; ++k) {
        const float g = dq[k];
        if (g == 0.0f) continue;
        const float* row = WT + static_cast<size_t>(k) * static_cast<size_t>(n);
        float* grow = dWT + static_cast<size_t>(k) * static_cast<size_t>(n);
        for (int m = 0; m < n; ++m) grow[m] += u[m] * g;
        for (int m = 0; m < 2 * kDim; ++m) du[m] += row[m] * g;
    }
}

// Sums the gradients of all chunks in their order; returns the sum of squares.
CUPELLA_RT_CLONES inline double reduce_chunks(const float* const* __restrict chunk, size_t lo, size_t hi, double* __restrict out) noexcept {
    double squares = 0.0;
    for (size_t a = lo; a < hi; a += 512) {
        const size_t n = std::min<size_t>(512, hi - a);
        double* o = out + a;
        for (size_t p = 0; p < n; ++p) o[p] = 0.0 + static_cast<double>(chunk[0][a + p]);
        for (int c = 1; c < kChunks; ++c) {
            const float* g = chunk[c] + a;
            for (size_t p = 0; p < n; ++p) o[p] += static_cast<double>(g[p]);
        }
        for (size_t p = 0; p < n; ++p) squares += o[p] * o[p];
    }
    return squares;
}

struct AdamStep { float rate, unbias, decay, keep_mean, new_mean, keep_square, new_square, eps; };

CUPELLA_RT_CLONES inline void adam_update(const AdamStep& a, float clip, const double* __restrict grad, size_t lo, size_t hi,
                                          float* __restrict mean, float* __restrict square, float* __restrict w) noexcept {
    for (size_t p = lo; p < hi; ++p) {
        const float g = static_cast<float>(grad[p]) * clip;
        const float mp = a.keep_mean * mean[p] + a.new_mean * g;
        const float vp = a.keep_square * square[p] + a.new_square * g * g;
        mean[p] = mp;
        square[p] = vp;
        w[p] = w[p] * a.decay - a.rate * mp / (std::sqrt(vp * a.unbias) + a.eps);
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

    // Embeddings and convolutions.
    void forward_conv(const uint8_t* tok, int L, Scratch& sc) const noexcept {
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
    }

    float forward_one(const uint8_t* tok, int L, const float* g_raw, Scratch& sc) const noexcept {
        forward_conv(tok, L, sc);
        float* u = sc.u.data();
        pool(sc.h[kDepth].data(), L, u, u + kDim, sc.argmax.data());
        for (int g = 0; g < lay.n_global; ++g) {
            const float v = (g_raw[g] - g_mu[static_cast<size_t>(g)]) * g_inv_sd[static_cast<size_t>(g)];
            u[2 * kDim + g] = std::clamp(std::isfinite(v) ? v : 0.0f, -6.0f, 6.0f);
        }
        const float* hb1 = w.data() + lay.off_hb1;
        for (int k = 0; k < kHid; ++k) sc.q_pre[static_cast<size_t>(k)] = hb1[k];
        add_hidden(u, w.data() + lay.off_h1, lay.head_in, sc.q_pre.data());
        const float* h2 = w.data() + lay.off_h2;
        float out = w[lay.off_hb2];
        for (int k = 0; k < kHid; ++k) {
            const float a = sc.q_pre[static_cast<size_t>(k)] > 0.0f ? sc.q_pre[static_cast<size_t>(k)] : 0.0f;
            sc.q_act[static_cast<size_t>(k)] = a;
            out += a * h2[k];
        }
        return out;
    }

    // Weights or gradients from the layout of the model to that of the optimiser, and back.
    void change_layout(const float* from, float* to, bool to_optimiser) const {
        std::memcpy(to, from, lay.total * sizeof(float));
        for (int l = 0; l < kDepth; ++l)
            for (int k = 0; k < kKernel; ++k) {
                const size_t at = lay.off_w[static_cast<size_t>(l)] + static_cast<size_t>(k * kDim * kDim);
                to_columns(from + at, to + at, kDim, kDim);
            }
        if (to_optimiser) to_columns(from + lay.off_h1, to + lay.off_h1, lay.head_in, kHid);
        else to_columns(from + lay.off_h1, to + lay.off_h1, kHid, lay.head_in);
    }

    // Sum of squares of a gradient in the layout of the optimiser, added in the order of the model's parameters.
    double squared_norm(const double* g) const noexcept {
        double sum = 0.0;
        const auto plain = [&](size_t from, size_t to) { for (size_t p = from; p < to; ++p) sum += g[p] * g[p]; };
        const auto turned = [&](size_t at, size_t inputs, size_t outputs) {
            for (size_t i = 0; i < inputs; ++i) for (size_t j = 0; j < outputs; ++j) { const double v = g[at + j * inputs + i]; sum += v * v; }
        };
        plain(0, lay.off_w[0]);
        for (size_t l = 0; l < kDepth; ++l) {
            for (size_t k = 0; k < kKernel; ++k) turned(lay.off_w[l] + k * kDim * kDim, kDim, kDim);
            plain(lay.off_b[l], lay.off_b[l] + kDim);
        }
        turned(lay.off_h1, static_cast<size_t>(lay.head_in), kHid);
        plain(lay.off_hb1, lay.total);
        return sum;
    }

    // Adds gradient of dL/dout (scalar `g_out`) for this peptide into `grad` (size lay.total). `columns` holds the weights in
    // the layout of the optimiser, and so does `grad` the gradient.
    void backward_one(const uint8_t* tok, int L, float g_out, Scratch& sc, float* grad, const float* columns) const noexcept {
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
        std::array<float, 2 * kDim> du{};
        hidden_bwd(dq.data(), sc.u.data(), columns + lay.off_h1, lay.head_in, grad + lay.off_h1, du.data());
        float* d_cur = sc.d_cur.data();
        for (int t = 0; t < L; ++t) {
            float* dst = d_cur + t * kDim;
            for (int j = 0; j < kDim; ++j) dst[j] = du[static_cast<size_t>(j)] * 0.1f;
        }
        for (int j = 0; j < kDim; ++j) {
            if (L > 0) d_cur[sc.argmax[static_cast<size_t>(j)] * kDim + j] += du[static_cast<size_t>(kDim + j)];
        }
        for (int l = kDepth - 1; l >= 0; --l) {
            conv_bwd(sc.h[l].data(), sc.pre[l].data(), columns + lay.off_w[static_cast<size_t>(l)],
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
        forward_conv(tok, L, sc);
        pool(sc.h[kDepth].data(), L, trunk_out, trunk_out + kDim, sc.argmax.data());
    }

    float forward_head(const float* trunk_u, const float* g_raw, Scratch& sc) const noexcept {
        std::array<float, kHid> qp{};
        const float* H1 = w.data() + lay.off_h1;
        const float* hb1 = w.data() + lay.off_hb1;
        for (int k = 0; k < kHid; ++k) qp[static_cast<size_t>(k)] = hb1[k];
        add_hidden(trunk_u, H1, 2 * kDim, qp.data());
        sc.ensure(1, lay.head_in);
        for (int g = 0; g < lay.n_global; ++g) {
            const float v = (g_raw[g] - g_mu[static_cast<size_t>(g)]) * g_inv_sd[static_cast<size_t>(g)];
            sc.u[static_cast<size_t>(g)] = std::clamp(std::isfinite(v) ? v : 0.0f, -6.0f, 6.0f);
        }
        add_hidden(sc.u.data(), H1 + static_cast<size_t>(2 * kDim) * kHid, lay.n_global, qp.data());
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
                const float r = forward_head(trunks.data() + u * (2 * kDim), global_feats + static_cast<size_t>(i) * lay.n_global, sc);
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
                               int epochs, int n_threads) {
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
    std::vector<float> adam_m(P, 0.0f), adam_v(P, 0.0f), columns(P, 0.0f);   // in the layout of the optimiser
    std::vector<double> grad(P, 0.0);
    m.change_layout(m.w.data(), columns.data(), true);
    std::vector<std::vector<float>> chunk_grad(kChunks, std::vector<float>(P, 0.0f));
    std::vector<Scratch> chunk_sc(kChunks);
    std::array<const float*, kChunks> chunk_at{};
    for (size_t c = 0; c < chunk_at.size(); ++c) chunk_at[c] = chunk_grad[c].data();
    constexpr int64_t kParts = 64;                  // of the parameters, for the threads; the sums do not depend on it
    std::array<double, kParts> squares{};
    const auto part = [&](int64_t q) { return P * static_cast<size_t>(q) / static_cast<size_t>(kParts); };

    // Weight-decay mask: decay conv/linear weights, not biases or embeddings? AdamW decays all (same as PyTorch AdamW).
    [[maybe_unused]] const int nt = std::max(1, n_threads);
    const int n_epochs = std::max(1, epochs);
    constexpr double kTop = 8e-3, kWd = 1e-4, kB1 = 0.9, kB2 = 0.999, kEps = 1e-8;
    int step = 0;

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

    for (int ep = 0; ep < n_epochs; ++ep) {
        const uint64_t salt = mix64(static_cast<uint64_t>(ep + 1) * 0xD6E8FEB86659FD93ULL);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const uint64_t ha = mix64(bank.hash[static_cast<size_t>(tr[a])] ^ salt ^ static_cast<uint64_t>(a));
            const uint64_t hb = mix64(bank.hash[static_cast<size_t>(tr[b])] ^ salt ^ static_cast<uint64_t>(b));
            return ha != hb ? ha < hb : a < b;
        });
        const size_t n_batches = tr.size() / kBatch;
        for (size_t b_i = 0; b_i < n_batches; ++b_i) {
            const size_t base = b_i * kBatch;
            const double cur_lr = one_cycle(kTop, step, static_cast<double>(n_epochs) * static_cast<double>(n_batches));
            ++step;
            const double bc1 = 1.0 - std::pow(kB1, step);
            const double bc2 = 1.0 - std::pow(kB2, step);
            const AdamStep adam{static_cast<float>(cur_lr / bc1), static_cast<float>(1.0 / bc2), static_cast<float>(1.0 - cur_lr * kWd),
                                static_cast<float>(kB1), static_cast<float>(1.0 - kB1), static_cast<float>(kB2), static_cast<float>(1.0 - kB2), static_cast<float>(kEps)};
            float clip = 1.0f;
#ifdef _OPENMP
            #pragma omp parallel num_threads(nt)
#endif
            {
#ifdef _OPENMP
                #pragma omp for schedule(static)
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
                        m.backward_one(bank.tok.data() + a, L, g, sc, cg, columns.data());
                    }
                }
                // Deterministic fixed-order reduction across the 16 chunks -> bit-identical 1t == Nt.
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int64_t q = 0; q < kParts; ++q) squares[static_cast<size_t>(q)] = reduce_chunks(chunk_at.data(), part(q), part(q + 1), grad.data());
#ifdef _OPENMP
                #pragma omp single
#endif
                {
                    // The norm is a sum in the order of the model's parameters. Its rounding is below 1e-10 of it, so
                    // that order matters only for a norm this close to the limit or above.
                    double about = 0.0;
                    for (double v : squares) about += v;
                    if (!(about < 1.0 - 1e-6)) {
                        const double gnorm2 = m.squared_norm(grad.data());
                        clip = gnorm2 > 1.0 ? static_cast<float>(1.0 / std::sqrt(gnorm2)) : 1.0f;
                    }
                }
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int64_t q = 0; q < kParts; ++q) adam_update(adam, clip, grad.data(), part(q), part(q + 1), adam_m.data(), adam_v.data(), columns.data());
            }
            // Keep pad token embedding strictly zero.
            std::memset(columns.data() + m.lay.off_aa, 0, kDim * sizeof(float));
            m.change_layout(columns.data(), m.w.data(), false);
        }
        const double vl = eval_val();
        m.epochs_trained = ep + 1;
        if (vl < m.loss_best) {
            m.loss_best = vl;
            best_w = m.w;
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

// x <- cs x - sn y and y <- sn x + cs y.
CUPELLA_RT_CLONES inline void rotate_rows(double* __restrict x, double* __restrict y, double cs, double sn, size_t n) noexcept {
    for (size_t k = 0; k < n; ++k) {
        const double a = x[k], b = y[k];
        x[k] = cs * a - sn * b;
        y[k] = sn * a + cs * b;
    }
}

// Deterministic cyclic Jacobi eigensolver for real symmetric p x p matrix A (row-major).
//
// A rotation (r, c) changes the rows and the columns r and c. Only the rows are rotated; the columns follow by copying,
// eight at a time, before anything reads them. These are the operations of the element-wise method on the same numbers.
inline void sym_eigh_jacobi(std::vector<double>& A, size_t p, std::vector<double>& evals, std::vector<double>& V) noexcept {
    constexpr size_t kBlock = 8;
    V.assign(p * p, 0.0);
    evals.resize(p, 0.0);
    if (p == 0) return;
    std::vector<double> rows(p * p, 0.0);       // eigenvectors in rows
    for (size_t i = 0; i < p; ++i) rows[i * p + i] = 1.0;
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
            double* const ar = A.data() + r * p;
            for (size_t c0 = r + 1; c0 < p; c0 += kBlock) {
                const size_t c1 = std::min(p, c0 + kBlock);
                std::array<bool, kBlock> turned{};
                size_t n_turned = 0;
                for (size_t c = c0; c < c1; ++c) {
                    const double apq = ar[c];
                    if (std::abs(apq) <= tol) continue;
                    double* const ac = A.data() + c * p;
                    for (size_t k = c0; k < c; ++k) if (turned[k - c0]) ac[k] = A[k * p + c];
                    const double app = ar[r], aqq = ac[c];
                    const double tau = (aqq - app) / (2.0 * apq);
                    const double t = (tau >= 0.0)
                        ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double cs = 1.0 / std::sqrt(1.0 + t * t);
                    const double sn = t * cs;
                    rotate_rows(ar, ac, cs, sn, p);
                    ar[r] = app - t * apq;
                    ac[c] = aqq + t * apq;
                    ar[c] = 0.0;
                    ac[r] = 0.0;
                    rotate_rows(rows.data() + r * p, rows.data() + c * p, cs, sn, p);
                    turned[c - c0] = true;
                    ++n_turned;
                }
                if (n_turned == 0) continue;
                for (size_t k0 = 0; k0 < p; k0 += kBlock) {
                    const size_t k1 = std::min(p, k0 + kBlock);
                    if (n_turned == kBlock && (k1 <= c0 || k0 >= c1) && (r < k0 || r >= k1)) {
                        for (size_t k = k0; k < k1; ++k)
                            for (size_t c = c0; c < c1; ++c) A[k * p + c] = A[c * p + k];
                        continue;
                    }
                    for (size_t k = k0; k < k1; ++k) {
                        if (k == r) continue;
                        // Of two turned rows of the block the later one holds the number.
                        const bool own = k >= c0 && k < c1 && turned[k - c0];
                        for (size_t c = c0; c < c1; ++c) if (turned[c - c0] && c != k && !(own && c < k)) A[k * p + c] = A[c * p + k];
                    }
                }
            }
            for (size_t k = 0; k < p; ++k) if (k != r) A[k * p + r] = ar[k];
        }
    }
    for (size_t i = 0; i < p; ++i) evals[i] = A[i * p + i];
    for (size_t i = 0; i < p; ++i) for (size_t j = 0; j < p; ++j) V[j * p + i] = rows[i * p + j];
}

// Rows j0 to j1 of the upper triangle of the sum over i of w[i] z_i z_i', and of the sum of w[i] y[i] z_i, for i0 <= i < i1.
CUPELLA_RT_CLONES inline void add_gram_block(const double* __restrict Z, size_t p, const double* __restrict w, const double* __restrict y, size_t i0, size_t i1,
                                             size_t j0, size_t j1, double* __restrict G, double* __restrict Zty) noexcept {
    for (size_t j = j0; j < j1; ++j) {
        double* const gr = G + j * p;
        for (size_t i = i0; i < i1; ++i) {
            if (!(w[i] > 0.0)) continue;
            const double* const zr = Z + i * p;
            Zty[j] += w[i] * y[i] * zr[j];
            const double wzj = w[i] * zr[j];
            for (size_t k = j; k < p; ++k) gr[k] += wzj * zr[k];
        }
    }
}

// Every entry is a sum of its own, added in the order of i, so entries may be split among threads and visited in blocks
// that fit the cache.
inline void weighted_gram(const double* Z, size_t n, size_t p, const double* w, const double* y, std::vector<double>& G, std::vector<double>& Zty, [[maybe_unused]] int n_threads) {
    constexpr size_t kRows = 64, kColumns = 8;
    const int64_t n_blocks = static_cast<int64_t>((p + kColumns - 1) / kColumns);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(dynamic, 1) if (n * p > 65536)
#endif
    for (int64_t b = 0; b < n_blocks; ++b) {
        const size_t j0 = static_cast<size_t>(b) * kColumns, j1 = std::min(p, j0 + kColumns);
        for (size_t i0 = 0; i0 < n; i0 += kRows) add_gram_block(Z, p, w, y, i0, std::min(n, i0 + kRows), j0, j1, G.data(), Zty.data());
    }
}

inline std::vector<double> fit_ridge_gcv(const double* Z, size_t n, size_t p, const double* y, const double* weights, int n_threads = 1) {
    std::vector<double> out(p, 0.0);
    if (n == 0 || p == 0) return out;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(y[i]) || (weights && !std::isfinite(weights[i])))
            throw std::invalid_argument("fit_ridge_gcv: y and weights must be finite");
        for (size_t j = 0; j < p; ++j)
            if (!std::isfinite(Z[i * p + j]))
                throw std::invalid_argument("fit_ridge_gcv: Z must be finite");
    }
    std::vector<double> G(p * p, 0.0), Zty(p, 0.0), use(n, 1.0);
    double y_norm2 = 0.0, n_eff = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (weights) use[i] = std::max(0.0, weights[i]);
        n_eff += use[i];
        if (use[i] > 0.0) y_norm2 += use[i] * y[i] * y[i];
    }
    weighted_gram(Z, n, p, use.data(), y, G, Zty, n_threads);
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

    // Quantization floor: a uniform quantization step h has standard deviation h / sqrt(12).
    double min_pos_diff = std::numeric_limits<double>::infinity();
    for (size_t i = 1; i < n; ++i) {
        const double d = e[i] - e[i - 1];
        if (d > 1e-12 && d < min_pos_diff) min_pos_diff = d;
    }
    const double quant_floor = std::isfinite(min_pos_diff) ? (min_pos_diff / std::sqrt(12.0)) : 0.0;
    const double spread_floor = std::max(1e-3 * window, quant_floor);

    auto shortest_interval = [&](size_t k) -> std::pair<double, double> {
        k = std::min(n - 1, std::max<size_t>(1, k));
        size_t best_j = 0;
        double best_gap = e[k] - e[0];
        for (size_t j = 1; j + k < n; ++j) {
            const double g = e[j + k] - e[j];
            if (g < best_gap) { best_gap = g; best_j = j; }
        }
        return {0.5 * (e[best_j] + e[best_j + k]), best_gap};
    };

    const double med = e[n / 2];
    std::vector<double> devs(n);
    for (size_t i = 0; i < n; ++i) devs[i] = std::abs(e[i] - med);
    std::nth_element(devs.begin(), devs.begin() + static_cast<std::ptrdiff_t>(n / 2), devs.end());
    const double mad_s = std::max(spread_floor, 1.4826 * devs[n / 2]);
    const auto [c_half, g_half] = shortest_interval(n / 2);
    const auto [c_qtr, g_qtr] = shortest_interval(std::max<size_t>(5, n / 4));
    const auto [c_tenth, g_tenth] = shortest_interval(std::max<size_t>(5, n / 10));

    struct Seed { double c, s, ch; };
    const std::array<Seed, 4> seeds{{
        {c_half, std::max(spread_floor, g_half / 1.34898), 0.2},
        {med, mad_s, 0.1},
        {c_qtr, std::max(spread_floor, g_qtr / 0.637), 0.5},
        {c_tenth, std::max(spread_floor, g_tenth * 4.0), 0.5},
    }};

    constexpr double kInvSqrt2Pi = 0.39894228040143267794;
    std::vector<double> w(n, 0.0);
    double best_ll = -std::numeric_limits<double>::infinity();
    double best_c = med, best_s = mad_s, best_ch = 0.5;

    for (const Seed& sd : seeds) {
        double centre = sd.c;
        double spread = std::max(spread_floor, sd.s);
        double chance = std::clamp(sd.ch, 1e-6, 1.0 - 1e-6);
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
            const double before = spread;
            total = std::max(1e-300, total);
            centre = we_sum / total;
            double var_sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double d = e[i] - centre;
                var_sum += w[i] * d * d;
            }
            spread = std::max(std::sqrt(var_sum / total), spread_floor);
            chance = std::clamp(1.0 - total / static_cast<double>(n), 1e-6, 1.0 - 1e-6);
            if (std::abs(spread - before) <= 1e-6 * spread) break;
        }
        const double inv_s = 1.0 / spread;
        const double norm_c = (1.0 - chance) * kInvSqrt2Pi * inv_s;
        const double bg = chance / (2.0 * window);
        double ll = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double z = (e[i] - centre) * inv_s;
            ll += std::log(std::max(1e-300, norm_c * std::exp(-0.5 * z * z) + bg));
        }
        if (ll > best_ll) {
            best_ll = ll;
            best_c = centre;
            best_s = spread;
            best_ch = chance;
        }
    }
    return {best_c, best_s, best_ch};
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
